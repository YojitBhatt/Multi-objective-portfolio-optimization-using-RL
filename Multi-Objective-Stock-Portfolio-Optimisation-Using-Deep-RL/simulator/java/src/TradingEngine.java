import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class TradingEngine {
    private final Account account;
    private final RiskManager riskManager;

    public TradingEngine(double initialCash) {
        this.account = new Account(initialCash);
        this.riskManager = new RiskManager();
    }

    public synchronized void reset(double initialCash) {
        account.reset(initialCash);
    }

    public synchronized Account getAccount() {
        return account;
    }

    public synchronized List<Trade> rebalance(
            double capital,
            Map<String, Double> weights,
            Map<String, Double> prices,
            double feeBps) {
        double feeRate = feeBps / 10000.0;
        if (account.getPortfolio().getHoldings().isEmpty() && capital > 0) {
            account.reset(capital);
        }
        List<Trade> fills = new ArrayList<>();
        for (Map.Entry<String, Double> entry : weights.entrySet()) {
            String ticker = entry.getKey();
            double w = entry.getValue();
            double price = prices.getOrDefault(ticker, 100.0);
            if (price <= 0 || w <= 0) continue;

            double targetGross = capital * w;
            double fee = targetGross * feeRate;
            double netNotional = Math.max(0.0, targetGross - fee);
            double shares = netNotional / price;

            Order order = new Order(ticker, Order.Side.BUY, shares, price);
            if (riskManager.validateOrder(order, account, feeRate)) {
                account.debit(netNotional + fee);
                account.getPortfolio().updateHolding(ticker, shares);
                Trade trade = new Trade(ticker, Order.Side.BUY, shares, price, fee);
                account.getLedger().add(new Transaction(trade));
                fills.add(trade);
            }
        }
        return fills;
    }
}
