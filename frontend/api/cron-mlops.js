export default async function handler(req, res) {
  const cronSecret = process.env.CRON_SECRET;
  const authHeader = req.headers.authorization || "";

  if (!cronSecret || authHeader !== `Bearer ${cronSecret}`) {
    return res.status(401).json({ detail: "Unauthorized cron invocation" });
  }

  const backendBase = (process.env.BACKEND_API_URL || process.env.VITE_API_URL || "").replace(/\/$/, "");
  if (!backendBase) {
    return res.status(500).json({ detail: "BACKEND_API_URL or VITE_API_URL is not configured" });
  }

  try {
    const response = await fetch(`${backendBase}/api/v1/mlops/sync-and-train`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Cron-Secret": cronSecret,
      },
      body: JSON.stringify({
        force_retrain: true,
        fetch_live: true,
        run_sync: false,
      }),
    });

    const text = await response.text();
    let payload;
    try {
      payload = JSON.parse(text);
    } catch {
      payload = { raw: text };
    }

    return res.status(response.status).json(payload);
  } catch (err) {
    return res.status(502).json({
      detail: `Failed to reach backend MLOps endpoint: ${err?.message || "Unknown error"}`,
    });
  }
}
