const express = require("express");
const fetch = require("node-fetch");
const app = express();
app.use(express.json());

// Set your Hugging Face inference API key in HF_API_KEY
const HF_KEY = process.env.HF_API_KEY || "PASTE_YOUR_KEY";

app.post("/api/classify", async (req, res) => {
  const { mode, data, model } = req.body;
  if (!mode || !data || !model) {
    return res.status(400).json({ error: "mode, data, model are required" });
  }

  const endpoint = `https://api-inference.huggingface.co/models/${model}`;

  const payload = {
    inputs: data,
    options: { wait_for_model: true },
  };

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${HF_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    const result = await response.json();

    if (!response.ok) {
      return res.status(response.status).json({ error: result, statusText: response.statusText });
    }

    return res.json({ model, mode, result });
  } catch (error) {
    return res.status(500).json({ error: error.message });
  }
});

app.listen(3000, () => {
  console.log("Server running on http://localhost:3000");
});
