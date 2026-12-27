public class RiskManager {
    public boolean validateOrder(Order order, Account account, double feeRate) {
        if (order.getShares() <= 0 || order.getLimitPrice() <= 0) {
            return false;
        }
        if (order.getSide() == Order.Side.BUY) {
            double notional = order.getShares() * order.getLimitPrice();
            double totalCost = notional * (1.0 + feeRate);
            return account.getCash() + 1e-6 >= totalCost;
        } else {
            return account.getPortfolio().getShares(order.getTicker()) + 1e-6 >= order.getShares();
        }
    }
}
