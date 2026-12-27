public class Trade {
    private final String ticker;
    private final Order.Side side;
    private final double shares;
    private final double fillPrice;
    private final double fee;

    public Trade(String ticker, Order.Side side, double shares, double fillPrice, double fee) {
        this.ticker = ticker;
        this.side = side;
        this.shares = shares;
        this.fillPrice = fillPrice;
        this.fee = fee;
    }

    public String getTicker() { return ticker; }
    public Order.Side getSide() { return side; }
    public double getShares() { return shares; }
    public double getFillPrice() { return fillPrice; }
    public double getFee() { return fee; }
}
