let session;

async function loadModel() {
    session = await ort.InferenceSession.create("banknote_model.onnx");
}
loadModel();

function softmax(arr) {
    const exp = arr.map(x => Math.exp(x));
    const sum = exp.reduce((a, b) => a + b, 0);
    return exp.map(x => x / sum);
}

async function predict() {

    const input = new Float32Array([
        parseFloat(f1.value),
        parseFloat(f2.value),
        parseFloat(f3.value),
        parseFloat(f4.value)
    ]);

    const tensor = new ort.Tensor("float32", input, [1,4]);

    const feeds = {};
    feeds[session.inputNames[0]] = tensor;

    const results = await session.run(feeds);

    const output = Object.values(results)[0].data;

    // Apply softmax to get probabilities
    const probs = softmax(output);

    const prediction = probs[0] > probs[1] ? "Fake Note" : "Genuine Note";

    const confidence = Math.max(...probs);

    document.getElementById("result").innerText =
        "Prediction: " + prediction +
        "\nConfidence: " + confidence.toFixed(3);
}