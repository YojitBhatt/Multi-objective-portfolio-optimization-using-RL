import java.util.ArrayList;
import java.util.List;

public class Account {
    private double cash;
    private final Portfolio portfolio;
    private final List<Transaction> ledger = new ArrayList<>();

    public Account(double initialCash) {
        this.cash = initialCash;
        this.portfolio = new Portfolio();
    }

    public double getCash() { return cash; }
    public void debit(double amount) { this.cash -= amount; }
    public void credit(double amount) { this.cash += amount; }
    public Portfolio getPortfolio() { return portfolio; }
    public List<Transaction> getLedger() { return ledger; }

    public void reset(double newCash) {
        this.cash = newCash;
        this.portfolio.clear();
        this.ledger.clear();
    }
}
