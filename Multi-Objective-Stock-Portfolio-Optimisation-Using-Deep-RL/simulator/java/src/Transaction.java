import java.time.Instant;

public class Transaction {
    private final Trade trade;
    private final Instant timestamp;

    public Transaction(Trade trade) {
        this.trade = trade;
        this.timestamp = Instant.now();
    }

    public Trade getTrade() { return trade; }
    public Instant getTimestamp() { return timestamp; }
}
