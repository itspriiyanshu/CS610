#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <map>
#include <string>
#include <sstream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <random>
#include <cctype>

using namespace std;

vector<string> X;
mutex x_mutex;

queue<string> Y;
const size_t QUEUE_SIZE = 10;
mutex y_mutex;
condition_variable y_not_empty;
condition_variable y_not_full;

map<string, int> Z;
mutex z_mutex;

int active_producers;

void producer()
{
    while (true)
    {
        string filename;

        {
            lock_guard<mutex> lock(x_mutex);

            if (X.empty())
                break;

            static thread_local mt19937 gen(random_device{}());

            uniform_int_distribution<size_t> dist(0, X.size() - 1);
            size_t idx = dist(gen);

            filename = X[idx];

            X[idx] = X.back();
            X.pop_back();
        }

        ifstream fin(filename);

        if (!fin.is_open())
        {
            cerr << "Could not open file: " << filename << '\n';
            continue;
        }

        string line;

        while (getline(fin, line))
        {
            unique_lock<mutex> lock(y_mutex);

            y_not_full.wait(lock, [] {
                return Y.size() < QUEUE_SIZE;
            });

            Y.push(line);

            lock.unlock();
            y_not_empty.notify_one();
        }

        fin.close();
    }

    {
        lock_guard<mutex> lock(y_mutex);

        active_producers--;

        if (active_producers == 0)
        {
            y_not_empty.notify_all();
        }
    }
}

void consumer()
{
    while (true)
    {
        string line;

        {
            unique_lock<mutex> lock(y_mutex);

            y_not_empty.wait(lock, [] {
                return !Y.empty() || active_producers == 0;
            });

            if (Y.empty() && active_producers == 0)
                return;

            line = Y.front();
            Y.pop();

            y_not_full.notify_one();
        }

        stringstream ss(line);
        string word;

        map<string, int> local_counts;

        while (ss >> word)
        {
            while (!word.empty() &&
                   ispunct(static_cast<unsigned char>(word.front())))
            {
                word.erase(word.begin());
            }

            while (!word.empty() &&
                   ispunct(static_cast<unsigned char>(word.back())))
            {
                word.pop_back();
            }

            if (word.empty())
                continue;

            local_counts[word]++;
        }

        if (!local_counts.empty())
        {
            lock_guard<mutex> lock(z_mutex);

            for (const auto &[word_name, count] : local_counts)
            {
                Z[word_name] += count;
            }
        }
    }
}

int main(int argc, char *argv[])
{
    if (argc != 4)
    {
        cerr << "Usage: " << argv[0]
             << " <input_file> <N_producers> <M_consumers>\n";
        return 1;
    }

    string input_file = argv[1];
    int N = stoi(argv[2]);
    int M = stoi(argv[3]);

    if (N <= 0 || M <= 0)
    {
        cerr << "Number of producers and consumers must be positive.\n";
        return 1;
    }

    ifstream fin(input_file);

    if (!fin.is_open())
    {
        cerr << "Could not open input file: " << input_file << '\n';
        return 1;
    }

    string filename;

    while (getline(fin, filename))
    {
        if (!filename.empty())
            X.push_back(filename);
    }

    fin.close();

    active_producers = N;

    vector<thread> producers;
    for (int i = 0; i < N; ++i)
    {
        producers.emplace_back(producer);
    }

    vector<thread> consumers;
    for (int i = 0; i < M; ++i)
    {
        consumers.emplace_back(consumer);
    }

    for (auto &t : producers)
        t.join();

    for (auto &t : consumers)
        t.join();

    for (const auto &[word, count] : Z)
    {
        cout << word << ' ' << count << '\n';
    }

    return 0;
}