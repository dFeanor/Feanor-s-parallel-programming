#include <mpi.h>
#include <pthread.h>

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <queue>
#include <vector>

namespace {

constexpr int REQUEST_TAG = 1;
constexpr int REPLY_TAG = 2;
constexpr int noMoreJobs = -1;
constexpr std::size_t lowWater = 1;

void checkPthread(int code, int rank, const char* operation)
{
    if (code != 0) {
        std::fprintf(stderr, "Rank %d: %s failed (pthread error %d)\n", rank, operation, code);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        std::abort();
    }
}

struct IterationState {
    const int rank;
    const int size;
    const int jobCount;
    std::queue<int> ownJobs;
    std::queue<int> receivedJobs;
    pthread_mutex_t mutex;
    pthread_cond_t jobAvailable;
    pthread_cond_t needToFetch;
    bool fetcherDone = false;

    std::vector<int> completed;
    long long repetitions = 0;
    long long sent = 0;
    long long received = 0;
    double sum = 0.0;

    IterationState(int rank, int size, int jobCount)
        : rank(rank), size(size), jobCount(jobCount), completed(jobCount, 0) {}

    IterationState(const IterationState&) = delete;
    IterationState& operator=(const IterationState&) = delete;

    void lock()
    {
        checkPthread(pthread_mutex_lock(&mutex), rank, "pthread_mutex_lock");
    }

    void unlock()
    {
        checkPthread(pthread_mutex_unlock(&mutex), rank, "pthread_mutex_unlock");
    }

    std::size_t queuedJobs() const
    {
        return ownJobs.size() + receivedJobs.size();
    }

    void signalIfLow()
    {
        if (queuedJobs() <= lowWater) {
            checkPthread(pthread_cond_signal(&needToFetch), rank, "pthread_cond_signal(needToFetch)");
        }
    }

    [[noreturn]] void protocolError(const char* message, int peer, int value) const
    {
        std::fprintf(stderr, "Rank %d, peer %d: %s (value %d)\n", rank, peer, message, value);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        std::abort();
    }
};

bool parseArguments(int argc, char* argv[], int& jobCount, int& iterations)
{
    if (argc > 3) {
        return false;
    }
    int* values[] = {&jobCount, &iterations};
    for (int i = 1; i < argc; ++i) {
        char* end = nullptr;
        errno = 0;
        const long value = std::strtol(argv[i], &end, 10);
        if (end == argv[i] || *end != '\0' || errno == ERANGE || value < 0 || value > INT_MAX) {
            return false;
        }
        *values[i - 1] = static_cast<int>(value);
    }
    return iterations >= 1;
}

int repeatCount(int id, int jobCount)
{
    return static_cast<int>(4096 * (1 + 8LL * id / jobCount));
}

double processJob(int repetitions)
{
    double result = 0.0;
    for (int j = 0; j < repetitions; ++j) {
        result += std::sqrt(static_cast<double>(j));
    }
    return result;
}

void* worker(void* argument)
{
    auto& state = *static_cast<IterationState*>(argument);
    for (;;) {
        state.lock();
        while (state.queuedJobs() == 0 && !state.fetcherDone) {
            checkPthread(pthread_cond_wait(&state.jobAvailable, &state.mutex),
                         state.rank, "pthread_cond_wait(jobAvailable)");
        }
        if (state.queuedJobs() == 0) {
            state.unlock();
            return nullptr;
        }
        auto& jobs = state.receivedJobs.empty() ? state.ownJobs : state.receivedJobs;
        const int id = jobs.front();
        jobs.pop();
        state.signalIfLow();
        state.unlock();

        const int repetitions = repeatCount(id, state.jobCount);
        state.sum += processJob(repetitions);
        ++state.completed[id];
        state.repetitions += repetitions;
    }
}

void* fetcher(void* argument)
{
    auto& state = *static_cast<IterationState*>(argument);
    std::vector<bool> closedDonors(state.size, false);
    closedDonors[state.rank] = true;
    int remainingDonors = state.size - 1;
    int donor = state.rank;
    const int request = 0;

    while (remainingDonors > 0) {
        state.lock();
        while (state.queuedJobs() > lowWater) {
            checkPthread(pthread_cond_wait(&state.needToFetch, &state.mutex),
                         state.rank, "pthread_cond_wait(needToFetch)");
        }
        state.unlock();

        do {
            donor = (donor + 1) % state.size;
        } while (closedDonors[donor]);

        int reply;
        MPI_Send(&request, 1, MPI_INT, donor, REQUEST_TAG, MPI_COMM_WORLD);
        MPI_Recv(&reply, 1, MPI_INT, donor, REPLY_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (reply == noMoreJobs) {
            closedDonors[donor] = true;
            --remainingDonors;
            continue;
        }
        if (reply < 0 || reply >= state.jobCount) {
            state.protocolError("Invalid job ID in reply", donor, reply);
        }
        state.lock();
        state.receivedJobs.push(reply);
        ++state.received;
        checkPthread(pthread_cond_signal(&state.jobAvailable), state.rank, "pthread_cond_signal(jobAvailable)");
        state.unlock();
    }

    state.lock();
    state.fetcherDone = true;
    checkPthread(pthread_cond_signal(&state.jobAvailable), state.rank, "pthread_cond_signal(jobAvailable)");
    state.unlock();
    return nullptr;
}

void* responder(void* argument)
{
    auto& state = *static_cast<IterationState*>(argument);
    std::vector<bool> closedClients(state.size, false);
    closedClients[state.rank] = true;
    int remainingClients = state.size - 1;

    while (remainingClients > 0) {
        int request;
        MPI_Status status;
        MPI_Recv(&request, 1, MPI_INT, MPI_ANY_SOURCE, REQUEST_TAG, MPI_COMM_WORLD, &status);
        const int client = status.MPI_SOURCE;
        if (request != 0 || closedClients[client]) {
            state.protocolError("Unexpected work request", client, request);
        }

        int reply = noMoreJobs;
        state.lock();
        // Only the initial queue can donate. Once empty, it stays empty for this iteration.
        if (!state.ownJobs.empty()) {
            reply = state.ownJobs.front();
            state.ownJobs.pop();
            state.signalIfLow();
        }
        state.unlock();

        MPI_Send(&reply, 1, MPI_INT, client, REPLY_TAG, MPI_COMM_WORLD);
        if (reply == noMoreJobs) {
            closedClients[client] = true;
            --remainingClients;
        } else {
            ++state.sent;
        }
    }
    return nullptr;
}

bool verifyIteration(const IterationState& state, int iteration)
{
    std::vector<int> globalCompleted;
    if (state.rank == 0) {
        globalCompleted.resize(state.jobCount);
    }
    if (state.jobCount > 0) {
        MPI_Reduce(state.completed.data(), globalCompleted.data(), state.jobCount,
                   MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    const long long localCounts[] = {state.repetitions, state.sent, state.received};
    long long globalCounts[3] = {};
    double globalSum = 0.0;
    MPI_Reduce(localCounts, globalCounts, 3, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&state.sum, &globalSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    int valid = 1;
    if (state.rank == 0) {
        const auto& [repetitions, sent, received] = globalCounts;
        long long completedJobs = 0;
        long long expectedRepetitions = 0;
        for (int id = 0; id < state.jobCount; ++id) {
            completedJobs += globalCompleted[id];
            expectedRepetitions += repeatCount(id, state.jobCount);
            if (globalCompleted[id] != 1 && valid) {
                std::cerr << "Iteration " << iteration << ", job " << id
                          << " completed " << globalCompleted[id] << " times\n";
                valid = 0;
            }
        }
        if (repetitions != expectedRepetitions || sent != received || !std::isfinite(globalSum)) {
            valid = 0;
        }
        std::cout << "iteration=" << iteration << " ranks=" << state.size
                  << " completed=" << completedJobs << " repetitions=" << repetitions
                  << " sent=" << sent << " received=" << received
                  << " sum=" << std::setprecision(17) << globalSum
                  << (valid ? " OK" : " FAIL") << '\n';
    }
    // Every rank has joined its three threads before contributing to the verdict.
    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return valid != 0;
}

bool runIteration(int rank, int size, int jobCount, int iteration)
{
    IterationState state(rank, size, jobCount);
    for (int id = 0; id < jobCount; ++id) {
        const long long initialRank = static_cast<long long>(id) * size / jobCount;
        if ((initialRank + iteration) % size == rank) {
            state.ownJobs.push(id);
        }
    }
    checkPthread(pthread_mutex_init(&state.mutex, nullptr), rank, "pthread_mutex_init");
    checkPthread(pthread_cond_init(&state.jobAvailable, nullptr), rank, "pthread_cond_init(jobAvailable)");
    checkPthread(pthread_cond_init(&state.needToFetch, nullptr), rank, "pthread_cond_init(needToFetch)");

    pthread_t responderThread, workerThread, fetcherThread;
    checkPthread(pthread_create(&responderThread, nullptr, responder, &state), rank, "pthread_create(responder)");
    checkPthread(pthread_create(&workerThread, nullptr, worker, &state), rank, "pthread_create(worker)");
    checkPthread(pthread_create(&fetcherThread, nullptr, fetcher, &state), rank, "pthread_create(fetcher)");
    checkPthread(pthread_join(workerThread, nullptr), rank, "pthread_join(worker)");
    checkPthread(pthread_join(fetcherThread, nullptr), rank, "pthread_join(fetcher)");
    checkPthread(pthread_join(responderThread, nullptr), rank, "pthread_join(responder)");

    const bool valid = verifyIteration(state, iteration);
    checkPthread(pthread_cond_destroy(&state.jobAvailable), rank, "pthread_cond_destroy(jobAvailable)");
    checkPthread(pthread_cond_destroy(&state.needToFetch), rank, "pthread_cond_destroy(needToFetch)");
    checkPthread(pthread_mutex_destroy(&state.mutex), rank, "pthread_mutex_destroy");
    return valid;
}

} // namespace

int main(int argc, char* argv[])
{
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) != MPI_SUCCESS) {
        std::cerr << "MPI_Init_thread failed\n";
        return EXIT_FAILURE;
    }

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided != MPI_THREAD_MULTIPLE) {
        std::fprintf(stderr, "Rank %d: MPI_THREAD_MULTIPLE required, provided %d\n", rank, provided);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        return EXIT_FAILURE;
    }
    std::set_terminate([] {
        std::fputs("Unhandled C++ exception in MPI job\n", stderr);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        std::abort();
    });

    int parameters[] = {257, 4, 1};
    auto& [jobCount, iterations, valid] = parameters;
    if (rank == 0) {
        valid = parseArguments(argc, argv, jobCount, iterations);
        if (!valid) {
            std::cerr << "Usage: lab5 [N >= 0 [iterations >= 1]] (integers in int range)\n";
        }
    }
    MPI_Bcast(parameters, 3, MPI_INT, 0, MPI_COMM_WORLD);
    bool success = valid != 0;
    for (int iteration = 0; success && iteration < iterations; ++iteration) {
        success = runIteration(rank, size, jobCount, iteration);
    }

    const int status = MPI_Finalize();
    return success && status == MPI_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
