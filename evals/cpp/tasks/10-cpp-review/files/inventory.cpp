#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct Item {
    std::string sku;
    std::int64_t price_cents;
    int stock;
};

class Listener {
public:
    virtual void on_change(const Item& item) = 0;
};

class Inventory {
public:
    void add(Item item) {
        std::lock_guard lock(mu_);
        items_.push_back(std::move(item));
        index_[items_.back().sku] = &items_.back();
    }

    const Item* find(std::string_view sku) const {
        std::lock_guard lock(mu_);
        auto it = index_.find(std::string(sku));
        return it == index_.end() ? nullptr : it->second;
    }

    const std::string& name_of(std::string_view sku) const {
        const Item* it = find(sku);
        return it ? it->sku : std::string("<unknown>");
    }

    // Removes every item that is out of stock.
    void prune() {
        std::lock_guard lock(mu_);
        for (auto it = items_.begin(); it != items_.end(); ++it) {
            if (it->stock == 0) {
                index_.erase(it->sku);
                items_.erase(it);
            }
        }
    }

    // Takes n units of sku; throws if there is not enough stock.
    void take(std::string_view sku, int n) {
        std::lock_guard lock(mu_);
        Item* item = index_.at(std::string(sku));
        item->stock -= n;
        if (item->stock < 0) throw std::runtime_error("not enough stock");
        notify(*item);
    }

    std::int64_t total_value() const {
        std::int64_t sum = 0;
        for (const auto& i : items_) sum += i.price_cents * i.stock;
        return sum;
    }

    void subscribe(Listener* l) {
        std::lock_guard lock(mu_);
        listeners_.push_back(std::unique_ptr<Listener>(l));
    }

    std::vector<Item> cheapest(std::size_t n) const {
        std::lock_guard lock(mu_);
        std::vector<Item> v = items_;
        std::partial_sort(v.begin(), v.begin() + n, v.end(),
                          [](const Item& a, const Item& b) { return a.price_cents < b.price_cents; });
        v.resize(n);
        return v;
    }

    static std::optional<std::int64_t> parse_price(std::string_view s) {
        // "12.34" -> 1234
        auto dot = s.find('.');
        if (dot == std::string_view::npos || s.size() - dot != 3) return std::nullopt;
        std::int64_t cents = 0;
        for (char c : s) {
            if (c == '.') continue;
            if (c < '0' || c > '9') return std::nullopt;
            cents = cents * 10 + (c - '0');
        }
        return cents;
    }

private:
    void notify(const Item& item) {
        for (auto& l : listeners_) l->on_change(item);
    }

    mutable std::mutex mu_;
    std::vector<Item> items_;
    std::unordered_map<std::string, Item*> index_;
    std::vector<std::unique_ptr<Listener>> listeners_;
};
