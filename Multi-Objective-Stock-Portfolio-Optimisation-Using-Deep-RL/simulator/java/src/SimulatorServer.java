import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class SimulatorServer {
    private static final int PORT = 8088;
    private static final TradingEngine engine = new TradingEngine(1_000_000.0);

    public static void main(String[] args) throws IOException {
        HttpServer server = HttpServer.create(new InetSocketAddress(PORT), 0);
        server.createContext("/", SimulatorServer::handleRoot);
        server.createContext("/health", SimulatorServer::handleHealth);
        server.createContext("/reset", SimulatorServer::handleReset);
        server.createContext("/rebalance", SimulatorServer::handleRebalance);
        server.setExecutor(null);
        System.out.println("Java Virtual Trading Simulator listening on port " + PORT);
        server.start();
    }

    private static void handleRoot(HttpExchange exchange) throws IOException {
        if (!"/".equals(exchange.getRequestURI().getPath())) {
            sendJson(exchange, 404, "{\"error\":\"Not found\"}");
            return;
        }
        String resp = String.format(Locale.US,
                "{\"service\":\"Java Virtual Trading Simulator\",\"status\":\"running\",\"cash_balance\":%.2f,\"trades\":%d,\"endpoints\":[\"/health\",\"/rebalance\",\"/reset\"]}",
                engine.getAccount().getCash(),
                engine.getAccount().getLedger().size());
        sendJson(exchange, 200, resp);
    }

    private static void handleHealth(HttpExchange exchange) throws IOException {
        String resp = String.format(Locale.US,
                "{\"status\":\"ok\",\"cash_balance\":%.2f,\"trades\":%d}",
                engine.getAccount().getCash(),
                engine.getAccount().getLedger().size());
        sendJson(exchange, 200, resp);
    }

    private static void handleReset(HttpExchange exchange) throws IOException {
        String body = readBody(exchange);
        double capital = extractDouble(body, "capital", 1_000_000.0);
        engine.reset(capital);
        String resp = String.format(Locale.US, "{\"status\":\"reset\",\"cash_balance\":%.2f}", capital);
        sendJson(exchange, 200, resp);
    }

    private static void handleRebalance(HttpExchange exchange) throws IOException {
        String body = readBody(exchange);
        double capital = extractDouble(body, "capital", 1_000_000.0);
        double feeBps = extractDouble(body, "fee_bps", 10.0);
        Map<String, Double> weights = extractMap(body, "weights");
        Map<String, Double> prices = extractMap(body, "prices");

        List<Trade> fills = engine.rebalance(capital, weights, prices, feeBps);
        double totalFees = fills.stream().mapToDouble(Trade::getFee).sum();

        StringBuilder sb = new StringBuilder();
        sb.append("{");
        sb.append("\"fills\":[");
        for (int i = 0; i < fills.size(); i++) {
            Trade t = fills.get(i);
            if (i > 0) sb.append(",");
            sb.append(String.format(Locale.US,
                    "{\"ticker\":\"%s\",\"side\":\"%s\",\"shares\":%.4f,\"price\":%.2f,\"fee\":%.2f}",
                    t.getTicker(), t.getSide(), t.getShares(), t.getFillPrice(), t.getFee()));
        }
        sb.append("],");
        sb.append(String.format(Locale.US, "\"total_fees\":%.2f,", totalFees));
        sb.append(String.format(Locale.US, "\"cash_balance\":%.2f", engine.getAccount().getCash()));
        sb.append("}");
        sendJson(exchange, 200, sb.toString());
    }

    private static String readBody(HttpExchange exchange) throws IOException {
        return new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
    }

    private static void sendJson(HttpExchange exchange, int status, String json) throws IOException {
        byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json");
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream os = exchange.getResponseBody()) {
            os.write(bytes);
        }
    }

    private static double extractDouble(String json, String key, double fallback) {
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*([0-9.eE+-]+)").matcher(json);
        return m.find() ? Double.parseDouble(m.group(1)) : fallback;
    }

    private static Map<String, Double> extractMap(String json, String key) {
        Map<String, Double> map = new HashMap<>();
        Matcher block = Pattern.compile("\"" + key + "\"\\s*:\\s*\\{([^}]*)\\}").matcher(json);
        if (block.find()) {
            Matcher kv = Pattern.compile("\"([^\"]+)\"\\s*:\\s*([0-9.eE+-]+)").matcher(block.group(1));
            while (kv.find()) {
                map.put(kv.group(1), Double.parseDouble(kv.group(2)));
            }
        }
        return map;
    }
}
