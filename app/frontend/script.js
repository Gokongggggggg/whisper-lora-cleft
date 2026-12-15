
const backendStatus = document.getElementById("backendStatus");
const statusDot = document.getElementById("statusDot");
const connectionLabel = document.getElementById("connectionLabel");

const recordButton = document.getElementById("recordButton");
const recordStatus = document.getElementById("recordStatus");
const recordHint = document.getElementById("recordHint");

const micRing = document.getElementById("micRing");
const liveIndicator = document.getElementById("liveIndicator");

const transcript = document.getElementById("transcript");
const clearButton = document.getElementById("clearButton");

// Recording state
let isRecording = false;
let isProcessing = false;

// Audio resources
let audioStream = null;
let audioContext = null;
let audioSource = null;
let processor = null;
let silentGain = null;

// Audio queue: only contains new, unprocessed samples
let audioChunks = [];
let bufferedSamples = 0;
let recordingSampleRate = 0;

// Chunk configuration
const CHUNK_DURATION = 3;
const CHUNK_OVERLAP = 0.5;
const MIN_FINAL_DURATION = 0.5;

let chunkWorker = null;
let overlapTail = null;
let hasSentFirstChunk = false;
let finalTranscript = "";

// Check backend connection
async function checkBackend() {
    try {
        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("Backend unavailable");
        }

        await response.json();

        backendStatus.textContent = "Backend connected";
        statusDot.classList.add("online");
        connectionLabel.textContent = "CONNECTED";
        recordButton.disabled = false;

    } catch (error) {
        console.error("Backend connection error:", error);

        backendStatus.textContent = "Backend is offline";
        statusDot.classList.remove("online");
        connectionLabel.textContent = "OFFLINE";
        recordButton.disabled = true;
    }
}

// Start microphone recording
async function startRecording() {
    if (isRecording || isProcessing) return;

    try {
        audioStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true
            }
        });

        audioContext = new AudioContext();
        await audioContext.resume();

        recordingSampleRate = audioContext.sampleRate;

        audioSource = audioContext.createMediaStreamSource(audioStream);

        processor = audioContext.createScriptProcessor(4096, 1, 1);

        silentGain = audioContext.createGain();
        silentGain.gain.value = 0;

        // Reset recording state
        audioChunks = [];
        bufferedSamples = 0;
        chunkWorker = null;
        overlapTail = null;
        hasSentFirstChunk = false;
        finalTranscript = "";

        transcript.textContent = "Listening...";

        isRecording = true;

        processor.onaudioprocess = (event) => {
            if (!isRecording) return;

            const inputData = event.inputBuffer.getChannelData(0);

            appendAudioSamples(inputData);
        };

        audioSource.connect(processor);
        processor.connect(silentGain);
        silentGain.connect(audioContext.destination);

        recordButton.innerHTML = '<span class="mic-icon">■</span>';
        recordButton.setAttribute("aria-label", "Stop recording");
        recordButton.classList.add("recording");

        micRing.classList.add("recording");

        liveIndicator.classList.add("active");
        liveIndicator.innerHTML = "<span></span> RECORDING";

        recordStatus.textContent = "Listening to your speech...";
        recordHint.textContent = "Partial transcription will appear while you speak";

    } catch (error) {
        console.error("Microphone error:", error);

        recordStatus.textContent = "Unable to access microphone";
        recordHint.textContent = "Please allow microphone permission";

        isRecording = false;
        cleanupAudio();
    }
}

// Calculate audio energy using RMS
function calculateRMS(audioData) {
    if (!audioData || audioData.length === 0) {
        return 0;
    }
    let sum = 0;

    for (let i = 0; i < audioData.length; i++) {
        sum += audioData[i] * audioData[i];
    }
    return Math.sqrt(sum / audioData.length);
}

// Detect whether audio contains meaningful sound
function isSpeechCandidate(audioData) {
    const rms = calculateRMS(audioData);
    console.log("Audio RMS:", rms.toFixed(5));
    // Initial threshold; must be calibrated using real recordings
    return rms >= 0.018;
}

// Add newly captured audio to the queue
function appendAudioSamples(samples) {
    if (!samples || samples.length === 0) return;

    const copiedSamples = new Float32Array(samples);

    audioChunks.push(copiedSamples);
    bufferedSamples += copiedSamples.length;

    processAvailableChunks(false);
}

// Take only the requested number of new samples
function takeAudioSamples(sampleCount) {
    const safeCount = Math.min(sampleCount, bufferedSamples);
    const selectedAudio = new Float32Array(safeCount);

    let copied = 0;

    while (copied < safeCount && audioChunks.length > 0) {
        const firstChunk = audioChunks[0];
        const remainingNeeded = safeCount - copied;
        const amount = Math.min(firstChunk.length, remainingNeeded);

        selectedAudio.set(firstChunk.subarray(0, amount), copied);

        copied += amount;
        bufferedSamples -= amount;

        if (amount === firstChunk.length) {
            audioChunks.shift();
        } else {
            audioChunks[0] = firstChunk.subarray(amount);
        }
    }

    return selectedAudio;
}

// Combine previous overlap with new audio
function concatenateAudio(first, second) {
    if (!first || first.length === 0) {
        return new Float32Array(second);
    }

    if (!second || second.length === 0) {
        return new Float32Array(first);
    }

    const combined = new Float32Array(first.length + second.length);

    combined.set(first, 0);
    combined.set(second, first.length);

    return combined;
}

// Process queued audio sequentially
async function processAvailableChunks(flush = false) {
    if (chunkWorker) {
        await chunkWorker;

        if (flush) {
            return processAvailableChunks(true);
        }

        return;
    }

    const sampleRate = recordingSampleRate;

    if (!sampleRate) return;

    const windowSamples = Math.floor(sampleRate * CHUNK_DURATION);
    const overlapSamples = Math.floor(sampleRate * CHUNK_OVERLAP);
    const strideSamples = windowSamples - overlapSamples;

    const minimumFinalSamples = Math.floor(
        sampleRate * MIN_FINAL_DURATION
    );

    chunkWorker = (async () => {
        while (true) {
            let samplesToSend = 0;

            if (!hasSentFirstChunk) {
                if (bufferedSamples >= windowSamples) {
                    samplesToSend = windowSamples;

                } else if (
                    flush &&
                    bufferedSamples >= minimumFinalSamples
                ) {
                    samplesToSend = bufferedSamples;
                }

            } else {
                if (bufferedSamples >= strideSamples) {
                    samplesToSend = strideSamples;

                } else if (
                    flush &&
                    bufferedSamples > 0 &&
                    bufferedSamples + (overlapTail?.length || 0) >= minimumFinalSamples
                ) {
                    samplesToSend = bufferedSamples;
                }
            }

            if (samplesToSend <= 0) {
                break;
            }

            // Take only fresh audio
            const newAudio = takeAudioSamples(samplesToSend);

            let audioData;

            if (hasSentFirstChunk && overlapTail) {
                audioData = concatenateAudio(
                    overlapTail,
                    newAudio
                );
            } else {
                audioData = newAudio;
            }

            // Preserve overlap for the next chunk
            overlapTail = audioData.slice(-overlapSamples);
            hasSentFirstChunk = true;

            // Skip chunks with very low audio energy
            if (!isSpeechCandidate(audioData)) {
                console.log("Silent/noise chunk skipped");
                continue;
            }

            const wavBlob = createWavBlob(
                [audioData],
                sampleRate
            );

            try {
                recordStatus.textContent = isRecording
                    ? "Recognizing speech..."
                    : "Finishing transcription...";

                recordHint.textContent = "Updating your transcription";

                const result = await sendChunkToBackend(wavBlob);

                if (result) {
                    updateTranscript(result);
                }

            } catch (error) {
                console.error("Chunk processing error:", error);

                recordStatus.textContent = "Some audio could not be processed";
                recordHint.textContent = error.message;
            }
        }
    })();

    try {
        await chunkWorker;

    } finally {
        chunkWorker = null;
    }

    // Process any remaining audio after Stop
    if (flush && bufferedSamples > 0) {
        await processAvailableChunks(true);
    }
}

// Send WAV chunk to FastAPI
async function sendChunkToBackend(wavBlob) {
    const formData = new FormData();

    formData.append(
        "file",
        wavBlob,
        "audio_chunk.wav"
    );

    const response = await fetch("/transcribe/chunk", {
        method: "POST",
        body: formData
    });

    let data;

    try {
        data = await response.json();

    } catch {
        throw new Error("Backend returned an invalid response");
    }

    if (!response.ok) {
        throw new Error(data.detail || "Chunk transcription failed");
    }

    if (!data.success) {
        throw new Error("Transcription was unsuccessful");
    }

    return (data.transcription || "").trim();
}

// Merge overlapping chunk transcriptions
function mergeTranscription(previousText, newText) {
    if (!previousText) return newText;
    if (!newText) return previousText;

    const previousWords = previousText.trim().split(/\s+/);
    const newWords = newText.trim().split(/\s+/);

    const normalize = (word) =>
        word.toLowerCase().replace(/[^\w']/g, "");

    const maxOverlap = Math.min(
        12,
        previousWords.length,
        newWords.length
    );

    let overlap = 0;

    for (let size = maxOverlap; size > 0; size--) {
        const previousPart = previousWords
            .slice(-size)
            .map(normalize);

        const newPart = newWords
            .slice(0, size)
            .map(normalize);

        if (
            previousPart.every(
                (word, index) =>
                    word !== "" && word === newPart[index]
            )
        ) {
            overlap = size;
            break;
        }
    }

    const remainingWords = newWords.slice(overlap);

    return [
        previousWords.join(" "),
        remainingWords.join(" ")
    ].filter(Boolean).join(" ");
}

// Update transcript display
function updateTranscript(newText) {
    if (!newText) return;

    finalTranscript = mergeTranscription(
        finalTranscript,
        newText
    );

    transcript.textContent = finalTranscript;

    recordStatus.textContent = isRecording
        ? "Listening and transcribing..."
        : "Transcription completed";

    recordHint.textContent = isRecording
        ? "Your transcription is being updated"
        : "You can record another sentence";
}

// Stop recording
async function stopRecording() {
    if (!isRecording) return;

    isRecording = false;
    isProcessing = true;

    recordButton.disabled = true;

    recordButton.innerHTML = '<span class="mic-icon">🎙</span>';
    recordButton.setAttribute("aria-label", "Start recording");

    recordButton.classList.remove("recording");
    micRing.classList.remove("recording");

    liveIndicator.classList.remove("active");
    liveIndicator.innerHTML = "<span></span> PROCESSING";

    recordStatus.textContent = "Finishing transcription...";
    recordHint.textContent = "Processing the remaining audio";

    cleanupAudio();

    try {
        await processAvailableChunks(true);

        if (!finalTranscript) {
            transcript.textContent = "No speech recognized.";
        }

        recordStatus.textContent = "Transcription completed";
        recordHint.textContent = "You can record another sentence";

    } catch (error) {
        console.error("Final processing error:", error);

        recordStatus.textContent = "Transcription failed";
        recordHint.textContent = error.message;

    } finally {
        audioChunks = [];
        bufferedSamples = 0;
        overlapTail = null;
        hasSentFirstChunk = false;

        isProcessing = false;
        recordButton.disabled = false;

        liveIndicator.classList.remove("active");
        liveIndicator.innerHTML = "<span></span> READY";
    }
}

// Clean up microphone and audio resources
function cleanupAudio() {
    if (processor) {
        processor.disconnect();
        processor.onaudioprocess = null;
        processor = null;
    }

    if (audioSource) {
        audioSource.disconnect();
        audioSource = null;
    }

    if (silentGain) {
        silentGain.disconnect();
        silentGain = null;
    }

    if (audioStream) {
        audioStream.getTracks().forEach(track => track.stop());
        audioStream = null;
    }

    if (audioContext && audioContext.state !== "closed") {
        audioContext.close().catch(error => {
            console.error("AudioContext close error:", error);
        });
    }

    audioContext = null;
}

// Convert Float32 audio to 16-bit PCM WAV
function createWavBlob(chunks, sampleRate) {
    const totalLength = chunks.reduce(
        (total, chunk) => total + chunk.length,
        0
    );

    const audioData = new Float32Array(totalLength);
    let offset = 0;

    for (const chunk of chunks) {
        audioData.set(chunk, offset);
        offset += chunk.length;
    }

    const wavBuffer = new ArrayBuffer(
        44 + audioData.length * 2
    );

    const view = new DataView(wavBuffer);

    function writeString(position, text) {
        for (let i = 0; i < text.length; i++) {
            view.setUint8(position + i, text.charCodeAt(i));
        }
    }

    writeString(0, "RIFF");
    view.setUint32(4, 36 + audioData.length * 2, true);
    writeString(8, "WAVE");

    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);

    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);

    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);

    writeString(36, "data");
    view.setUint32(40, audioData.length * 2, true);

    let position = 44;

    for (let i = 0; i < audioData.length; i++) {
        const sample = Math.max(
            -1,
            Math.min(1, audioData[i])
        );

        const int16 = sample < 0
            ? sample * 32768
            : sample * 32767;

        view.setInt16(position, int16, true);
        position += 2;
    }

    return new Blob(
        [wavBuffer],
        { type: "audio/wav" }
    );
}

// Record button
recordButton.addEventListener("click", async () => {
    if (isProcessing) return;

    if (!isRecording) {
        await startRecording();
    } else {
        await stopRecording();
    }
});

// Clear transcript
clearButton.addEventListener("click", () => {
    if (isRecording || isProcessing) return;

    finalTranscript = "";

    transcript.innerHTML = `
        <div class="empty-state">
            <span class="empty-icon">✎</span>
            <p>Your transcription will appear here.</p>
            <small>Your recognized speech will be displayed while you speak.</small>
        </div>
    `;

    recordStatus.textContent = "Microphone is ready";
    recordHint.textContent = "Press to start recording";
});

// Initialize
checkBackend();
