// C++ hot tier for TierManager, with LRU or S3-FIFO eviction.
//
// Rows live in one contiguous buffer of fixed-width records. A record is either
// dim FP32 values, or dim INT8 values followed by one FP32 scale; INT8 records
// are dequantized (value * scale) as they are copied out. An open-addressing
// hash map takes a (table, row id) key to a slot, and an
// intrusive doubly linked list over slots keeps LRU order. lookup() runs the
// whole per-ID pass of a batch in C++ for any mix of tables: hot hits are copied
// into the output, and each distinct missing key is recorded once with the
// output positions it must fill. complete() then takes the cold records (one
// bytes object or None per miss) and writes them straight into those output
// positions, promoting found rows into the LRU with one copy. There is no
// intermediate record array and no second decoded copy.
//
// S3-FIFO (Yang et al., SOSP 2023) keeps a small FIFO (10% of capacity), a main
// FIFO with 2-bit reinsertion and a ghost FIFO of recently evicted keys, the
// same as scripts/cachesim.cpp. A hit only bumps a counter, with no list move.
//
// With LRU, semantics match the Python HotTier + TierManager exactly: a repeated key that
// missed earlier in the same batch counts as a hit, a hot hit moves the row to
// most recent, and misses are inserted in first-seen order after the fetch.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

constexpr int kRowBits = 40;    // row ids < 2^40
constexpr int kTableBits = 23;  // table ids < 2^23, so a key never equals kEmpty
constexpr std::uint64_t kEmpty = ~std::uint64_t{0};
constexpr std::int32_t kNone = -1;

std::uint64_t make_key(std::int64_t table, std::int64_t row) {
    if (table < 0 || table >= (std::int64_t{1} << kTableBits))
        throw std::out_of_range("table id out of range");
    if (row < 0 || row >= (std::int64_t{1} << kRowBits))
        throw std::out_of_range("row id out of range");
    return (static_cast<std::uint64_t>(table) << kRowBits) | static_cast<std::uint64_t>(row);
}

// Linear-probing map from key to a nonnegative int32, sized once for at most
// max_items entries (load factor <= 0.5). Erase uses backward-shift deletion.
class FlatMap {
public:
    explicit FlatMap(std::size_t max_items) {
        std::size_t n = 8;
        while (n < 2 * max_items + 2) n <<= 1;
        mask_ = n - 1;
        keys_.assign(n, kEmpty);
        vals_.resize(n);
    }

    std::int32_t find(std::uint64_t key) const {
        for (std::size_t i = home(key);; i = (i + 1) & mask_) {
            if (keys_[i] == key) return vals_[i];
            if (keys_[i] == kEmpty) return kNone;
        }
    }

    void insert(std::uint64_t key, std::int32_t value) {  // key must be absent
        std::size_t i = home(key);
        while (keys_[i] != kEmpty) i = (i + 1) & mask_;
        keys_[i] = key;
        vals_[i] = value;
        ++size_;
    }

    void erase(std::uint64_t key) {  // key must be present
        std::size_t i = home(key);
        while (keys_[i] != key) i = (i + 1) & mask_;
        for (std::size_t j = i;;) {
            j = (j + 1) & mask_;
            if (keys_[j] == kEmpty) break;
            const std::size_t k = home(keys_[j]);
            // Leave entry j in place if its home slot k lies cyclically in (i, j].
            if (i <= j ? (i < k && k <= j) : (i < k || k <= j)) continue;
            keys_[i] = keys_[j];
            vals_[i] = vals_[j];
            i = j;
        }
        keys_[i] = kEmpty;
        --size_;
    }

    std::size_t size() const { return size_; }

private:
    std::size_t home(std::uint64_t x) const {  // splitmix64 finalizer
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<std::size_t>(x) & mask_;
    }

    std::size_t mask_ = 0, size_ = 0;
    std::vector<std::uint64_t> keys_;
    std::vector<std::int32_t> vals_;
};

using IdArray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using RowArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using RecordArray = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using MaskArray = py::array_t<bool, py::array::c_style | py::array::forcecast>;

class HotTier {
public:
    HotTier(std::int64_t capacity, std::int64_t dim, bool quantized, bool s3fifo)
        : capacity_(check_capacity(capacity)), dim_(dim), quantized_(quantized), s3fifo_(s3fifo),
          width_(quantized ? dim + static_cast<std::int64_t>(sizeof(float))
                           : dim * static_cast<std::int64_t>(sizeof(float))),
          index_(static_cast<std::size_t>(capacity)),
          s_cap_(std::max<std::int64_t>(1, capacity / 10)),
          m_cap_(std::max<std::int64_t>(1, capacity - s_cap_)),
          ghost_(s3fifo ? static_cast<std::size_t>(m_cap_) : 0) {
        if (dim <= 0) throw std::invalid_argument("dim must be positive");
        if (s3fifo_) {
            freq_.assign(capacity, 0);
            ring_.assign(static_cast<std::size_t>(m_cap_), kEmpty);
        }
        rows_.resize(static_cast<std::size_t>(capacity * width_));
        keys_.resize(capacity);
        prev_.resize(capacity);
        next_.resize(capacity);
    }

    // Returns (out, hits, miss_tables, miss_ids, fill_pos, fill_slot). Rows of out
    // at hot hits are filled. Every other position appears in fill_pos, and the
    // caller must set out[fill_pos[k]] to the cold row of miss fill_slot[k]; those
    // positions are uninitialized until then.
    py::tuple lookup(IdArray tables_in, IdArray ids_in) {
        if (tables_in.ndim() != 1 || ids_in.ndim() != 1 || tables_in.shape(0) != ids_in.shape(0))
            throw std::invalid_argument("tables and ids must be one-dimensional and equal length");
        const auto n = ids_in.shape(0);
        if (n > INT32_MAX) throw std::invalid_argument("batch too large");
        const std::int64_t* tables = tables_in.data();
        const std::int64_t* ids = ids_in.data();
        RowArray out({n, static_cast<py::ssize_t>(dim_)});
        float* o = out.mutable_data();

        std::int64_t hits = 0;
        std::vector<std::int64_t> miss_tables, miss_ids, fill_pos, fill_slot;
        {
            py::gil_scoped_release release;
            FlatMap miss_slot(static_cast<std::size_t>(n));
            for (py::ssize_t i = 0; i < n; ++i) {
                const std::uint64_t key = make_key(tables[i], ids[i]);
                const std::int32_t s = index_.find(key);
                if (s != kNone) {
                    on_hit(s);
                    read_row(s, o + i * dim_);
                    ++hits;
                    continue;
                }
                std::int32_t m = miss_slot.size() ? miss_slot.find(key) : kNone;
                if (m != kNone) {
                    ++hits;  // repeat of a key that already missed in this batch
                } else {
                    m = static_cast<std::int32_t>(miss_ids.size());
                    miss_slot.insert(key, m);
                    miss_tables.push_back(tables[i]);
                    miss_ids.push_back(ids[i]);
                }
                fill_pos.push_back(i);
                fill_slot.push_back(m);
            }
        }
        return py::make_tuple(out, hits, to_array(miss_tables), to_array(miss_ids),
                              to_array(fill_pos), to_array(fill_slot));
    }

    // Insert records in order, skipping entries whose found flag is false.
    void put_batch(IdArray tables_in, IdArray ids_in, RecordArray rows_in, MaskArray found_in) {
        const auto m = ids_in.ndim() == 1 ? ids_in.shape(0) : -1;
        if (m < 0 || tables_in.ndim() != 1 || tables_in.shape(0) != m || rows_in.ndim() != 2 ||
            rows_in.shape(0) != m || rows_in.shape(1) != width_ || found_in.ndim() != 1 ||
            found_in.shape(0) != m)
            throw std::invalid_argument(
                "put_batch expects tables (m,), ids (m,), records (m, width), found (m,)");
        if (capacity_ == 0) return;
        const std::int64_t* tables = tables_in.data();
        const std::int64_t* ids = ids_in.data();
        const std::uint8_t* rows = rows_in.data();
        const bool* found = found_in.data();
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < m; ++i)
            if (found[i]) put(make_key(tables[i], ids[i]), rows + i * width_);
    }

    // Decode cold records directly into the miss positions of `out` (the array
    // lookup() returned) and promote found rows. `values` has one entry per miss:
    // a bytes record of `width` bytes, or None when the cold tier has no such row.
    // None writes a zero row and is not cached. Returns how many values were None.
    std::int64_t complete(RowArray out, IdArray miss_tables, IdArray miss_ids, py::list values,
                          IdArray fill_pos, IdArray fill_slot) {
        const auto m = miss_ids.ndim() == 1 ? miss_ids.shape(0) : -1;
        const auto f = fill_pos.ndim() == 1 ? fill_pos.shape(0) : -1;
        if (m < 0 || miss_tables.ndim() != 1 || miss_tables.shape(0) != m ||
            static_cast<py::ssize_t>(values.size()) != m || f < 0 || fill_slot.ndim() != 1 ||
            fill_slot.shape(0) != f || out.ndim() != 2 || out.shape(1) != dim_)
            throw std::invalid_argument(
                "complete expects out (n, dim), misses (m,), values (m,), fill (f,)");
        const auto n = out.shape(0);
        const std::int64_t* pos = fill_pos.data();
        const std::int64_t* slot = fill_slot.data();
        for (py::ssize_t k = 0; k < f; ++k)
            if (pos[k] < 0 || pos[k] >= n || slot[k] < 0 || slot[k] >= m)
                throw std::out_of_range("complete: fill index out of range");

        struct Src {
            const std::uint8_t* data;
            bool found;
        };
        std::vector<Src> src(static_cast<std::size_t>(m));
        std::int64_t not_found = 0;
        for (py::ssize_t i = 0; i < m; ++i) {
            PyObject* item = PyList_GET_ITEM(values.ptr(), i);
            if (item == Py_None) {
                src[static_cast<std::size_t>(i)] = {nullptr, false};
                ++not_found;
                continue;
            }
            if (!PyBytes_Check(item) || PyBytes_GET_SIZE(item) != width_)
                throw std::invalid_argument("complete: each cold record must be width bytes or None");
            src[static_cast<std::size_t>(i)] = {
                reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(item)), true};
        }

        const std::int64_t* tables = miss_tables.data();
        const std::int64_t* ids = miss_ids.data();
        float* o = out.mutable_data();
        {
            py::gil_scoped_release release;
            for (py::ssize_t k = 0; k < f; ++k) {
                float* dst = o + pos[k] * dim_;
                const Src& s = src[static_cast<std::size_t>(slot[k])];
                if (s.found) decode(s.data, dst);
                else std::memset(dst, 0, static_cast<std::size_t>(dim_) * sizeof(float));
            }
            if (capacity_ != 0)
                for (py::ssize_t i = 0; i < m; ++i)
                    if (src[static_cast<std::size_t>(i)].found)
                        put(make_key(tables[i], ids[i]), src[static_cast<std::size_t>(i)].data);
        }
        return not_found;
    }

    std::int64_t size() const { return static_cast<std::int64_t>(index_.size()); }
    std::int64_t capacity() const { return capacity_; }
    std::int64_t dim() const { return dim_; }
    std::int64_t width() const { return width_; }
    bool quantized() const { return quantized_; }
    std::int64_t nbytes() const { return size() * width_; }

private:
    static std::int64_t check_capacity(std::int64_t capacity) {
        if (capacity < 0) throw std::invalid_argument("capacity must be nonnegative");
        if (capacity > INT32_MAX) throw std::invalid_argument("capacity too large");
        return capacity;
    }

    std::uint8_t* slot_row(std::int32_t s) {
        return rows_.data() + static_cast<std::size_t>(s) * width_;
    }

    void decode(const std::uint8_t* record, float* out) const {
        if (!quantized_) {
            std::memcpy(out, record, static_cast<std::size_t>(width_));
            return;
        }
        float scale;
        std::memcpy(&scale, record + dim_, sizeof(float));
        const auto* q = reinterpret_cast<const std::int8_t*>(record);
        for (std::int64_t d = 0; d < dim_; ++d) out[d] = static_cast<float>(q[d]) * scale;
    }

    void read_row(std::int32_t s, float* out) { decode(slot_row(s), out); }

    struct List {  // intrusive list over slots: head = oldest, tail = newest
        std::int32_t head = kNone, tail = kNone;
        std::int64_t size = 0;
    };

    void unlink(List& l, std::int32_t s) {
        if (prev_[s] != kNone) next_[prev_[s]] = next_[s]; else l.head = next_[s];
        if (next_[s] != kNone) prev_[next_[s]] = prev_[s]; else l.tail = prev_[s];
        --l.size;
    }

    void push_back(List& l, std::int32_t s) {
        prev_[s] = l.tail;
        next_[s] = kNone;
        if (l.tail != kNone) next_[l.tail] = s; else l.head = s;
        l.tail = s;
        ++l.size;
    }

    void on_hit(std::int32_t s) {
        if (s3fifo_) {
            if (freq_[s] < 3) ++freq_[s];
        } else if (s != lru_.tail) {
            unlink(lru_, s);
            push_back(lru_, s);
        }
    }

    void free_slot(std::int32_t s) {
        index_.erase(keys_[s]);
        free_.push_back(s);
    }

    void evict_main() {
        while (main_.size) {
            const std::int32_t s = main_.head;
            unlink(main_, s);
            if (freq_[s]) { --freq_[s]; push_back(main_, s); }
            else { free_slot(s); return; }
        }
    }

    void evict_small() {
        while (small_.size) {
            const std::int32_t s = small_.head;
            unlink(small_, s);
            if (freq_[s] > 1) {
                push_back(main_, s);
                if (main_.size > m_cap_) evict_main();
            } else {
                free_slot(s);
                ghost_push(keys_[s]);
                return;
            }
        }
    }

    void ghost_push(std::uint64_t key) {
        const std::uint64_t old = ring_[ghost_pos_];
        if (old != kEmpty && ghost_.find(old) == static_cast<std::int32_t>(ghost_pos_)) ghost_.erase(old);
        ring_[ghost_pos_] = key;
        ghost_.insert(key, static_cast<std::int32_t>(ghost_pos_));
        ghost_pos_ = (ghost_pos_ + 1) % ring_.size();
    }

    std::int32_t take_slot() {
        if (free_.empty()) return static_cast<std::int32_t>(used_++);
        const std::int32_t s = free_.back();
        free_.pop_back();
        return s;
    }

    void put(std::uint64_t key, const std::uint8_t* record) {
        std::int32_t s = index_.find(key);
        if (s != kNone) {
            on_hit(s);
        } else if (s3fifo_) {
            while (small_.size + main_.size >= capacity_) {
                if (small_.size >= s_cap_ || main_.size == 0) evict_small(); else evict_main();
            }
            s = take_slot();
            index_.insert(key, s);
            keys_[s] = key;
            freq_[s] = 0;
            if (ghost_.find(key) != kNone) { ghost_.erase(key); push_back(main_, s); }
            else push_back(small_, s);
        } else {
            if (used_ < capacity_) {
                s = static_cast<std::int32_t>(used_++);
            } else {  // evict least recently used, reuse its slot
                s = lru_.head;
                unlink(lru_, s);
                index_.erase(keys_[s]);
            }
            index_.insert(key, s);
            keys_[s] = key;
            push_back(lru_, s);
        }
        std::memcpy(slot_row(s), record, static_cast<std::size_t>(width_));
    }

    static py::array_t<std::int64_t> to_array(const std::vector<std::int64_t>& v) {
        py::array_t<std::int64_t> a(static_cast<py::ssize_t>(v.size()));
        if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), sizeof(std::int64_t) * v.size());
        return a;
    }

    std::int64_t capacity_, dim_;
    bool quantized_, s3fifo_;
    std::int64_t width_, used_ = 0;
    std::vector<std::uint8_t> rows_;
    std::vector<std::uint64_t> keys_;
    std::vector<std::int32_t> prev_, next_, free_;
    FlatMap index_;
    List lru_, small_, main_;
    std::int64_t s_cap_, m_cap_;
    std::vector<std::uint8_t> freq_;     // S3-FIFO access counter per slot, 0..3
    FlatMap ghost_;                      // S3-FIFO ghost key -> ring position
    std::vector<std::uint64_t> ring_;
    std::size_t ghost_pos_ = 0;
};

}  // namespace

PYBIND11_MODULE(_hot, m) {
    m.doc() = "C++ hot tier (LRU or S3-FIFO) with batched lookup";
    py::class_<HotTier>(m, "HotTier")
        .def(py::init<std::int64_t, std::int64_t, bool, bool>(), py::arg("capacity"),
             py::arg("dim"), py::arg("quantized") = false, py::arg("s3fifo") = false)
        .def("lookup", &HotTier::lookup, py::arg("tables"), py::arg("ids"))
        .def("put_batch", &HotTier::put_batch, py::arg("tables"), py::arg("ids"),
             py::arg("records"), py::arg("found"))
        .def("complete", &HotTier::complete, py::arg("out"), py::arg("miss_tables"),
             py::arg("miss_ids"), py::arg("values"), py::arg("fill_pos"), py::arg("fill_slot"))
        .def("__len__", &HotTier::size)
        .def_property_readonly("capacity", &HotTier::capacity)
        .def_property_readonly("dim", &HotTier::dim)
        .def_property_readonly("width", &HotTier::width)
        .def_property_readonly("quantized", &HotTier::quantized)
        .def_property_readonly("nbytes", &HotTier::nbytes);
}
