public class Order {
    public enum Side { BUY, SELL }

    private final String ticker;
    private final Side side;
    private final double shares;
    private final double limitPrice;

    public Order(String ticker, Side side, double shares, double limitPrice) {
        this.ticker = ticker;
        this.side = side;
        this.shares = shares;
        this.limitPrice = limitPrice;
    }

    public String getTicker() { return ticker; }
    public Side getSide() { return side; }
    public double getShares() { return shares; }
    public double getLimitPrice() { return limitPrice; }
}
