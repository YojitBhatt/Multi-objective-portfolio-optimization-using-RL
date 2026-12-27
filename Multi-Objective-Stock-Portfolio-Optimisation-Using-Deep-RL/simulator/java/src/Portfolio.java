import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

public class Portfolio {
    private final Map<String, Double> holdings = new HashMap<>();

    public void updateHolding(String ticker, double deltaShares) {
        double current = holdings.getOrDefault(ticker, 0.0);
        double next = current + deltaShares;
        if (next <= 1e-9) {
            holdings.remove(ticker);
        } else {
            holdings.put(ticker, next);
        }
    }

    public double getShares(String ticker) {
        return holdings.getOrDefault(ticker, 0.0);
    }

    public Map<String, Double> getHoldings() {
        return Collections.unmodifiableMap(holdings);
    }

    public void clear() {
        holdings.clear();
    }
}
