public class Asset {
    private final String ticker;
    private double price;

    public Asset(String ticker, double price) {
        if (ticker == null || ticker.isBlank()) {
            throw new IllegalArgumentException("Ticker must not be blank");
        }
        if (price <= 0) {
            throw new IllegalArgumentException("Price must be positive");
        }
        this.ticker = ticker;
        this.price = price;
    }

    public String getTicker() {
        return ticker;
    }

    public double getPrice() {
        return price;
    }

    public void setPrice(double price) {
        if (price > 0) {
            this.price = price;
        }
    }
}
