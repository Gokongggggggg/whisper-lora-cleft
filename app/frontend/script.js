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

// Audio file upload elements
const audioFileInput = document.getElementById("audioFileInput");
const uploadButton = document.getElementById("uploadButton");
const removeAudioButton = document.getElementById("removeAudioButton");
const uploadDropzone = document.getElementById("uploadDropzone");
const uploadFileName = document.getElementById("uploadFileName");
const uploadFileInfo = document.getElementById("uploadFileInfo");
const uploadProgress = document.getElementById("uploadProgress");
const uploadProgressLabel = document.getElementById("uploadProgressLabel");
const uploadProgressPercent = document.getElementById("uploadProgressPercent");
const uploadProgressFill = document.getElementById("uploadProgressFill");
const uploadProgressDetail = document.getElementById("uploadProgressDetail");
const uploadMessage = document.getElementById("uploadMessage");
const audioPreview = document.getElementById("audioPreview");
const audioPreviewPlayer = document.getElementById("audioPreviewPlayer");

// Recording state
let isRecording = false;
let isProcessing = false;
let isUploading = false;
let selectedAudioFile = null;
let selectedAudioObjectUrl = null;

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
        uploadButton.disabled = !selectedAudioFile;

    } catch (error) {
        console.error("Backend connection error:", error);

        backendStatus.textContent = "Backend is offline";
        statusDot.classList.remove("online");
        connectionLabel.textContent = "OFFLINE";

        recordButton.disabled = true;
        uploadButton.disabled = true;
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
    return rms >= 0.025;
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

// Process queued microphone audio sequentially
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
        : isUploading
            ? "Transcribing uploaded audio..."
            : "Transcription completed";

    recordHint.textContent = isRecording
        ? "Your transcription is being updated"
        : isUploading
            ? "Your uploaded audio is being processed"
            : "You can record another sentence or upload another file";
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

// Format file size for the upload panel
function formatFileSize(bytes) {
    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function setUploadProgress(percent, label, detail) {
    const safePercent = Math.max(0, Math.min(100, percent));

    uploadProgress.hidden = false;
    uploadProgressLabel.textContent = label;
    uploadProgressPercent.textContent = `${Math.round(safePercent)}%`;
    uploadProgressFill.style.width = `${safePercent}%`;
    uploadProgressDetail.textContent = detail;
}

function resetUploadProgress() {
    uploadProgress.hidden = true;
    uploadProgressLabel.textContent = "Preparing audio...";
    uploadProgressPercent.textContent = "0%";
    uploadProgressFill.style.width = "0%";
    uploadProgressDetail.textContent = "Your audio is being processed in short segments.";
}

function clearAudioPreview() {
    audioPreviewPlayer.pause();
    audioPreviewPlayer.removeAttribute("src");
    audioPreviewPlayer.load();
    audioPreview.hidden = true;

    if (selectedAudioObjectUrl) {
        URL.revokeObjectURL(selectedAudioObjectUrl);
        selectedAudioObjectUrl = null;
    }
}

function resetSelectedAudio() {
    selectedAudioFile = null;
    audioFileInput.value = "";
    clearAudioPreview();

    uploadFileName.textContent = "Choose an audio file";
    uploadFileInfo.textContent = "Click to browse your device · Audio formats supported by your browser";

    uploadDropzone.classList.remove("has-file");

    uploadButton.disabled = true;
    removeAudioButton.disabled = true;

    uploadMessage.textContent = "";

    resetUploadProgress();
}

function handleAudioFile(file) {
    if (!file) return;

    if (isRecording || isProcessing) return;

    const allowedAudioExtension = /\.(wav|mp3|m4a|ogg|oga|webm|flac|aac)$/i.test(file.name);
    const hasAudioMimeType = Boolean(file.type && file.type.startsWith("audio/"));

    if (!hasAudioMimeType && !allowedAudioExtension) {
        uploadMessage.textContent = "Unsupported file type. Please choose an audio file.";
        return;
    }

    // Maximum source file size: 100 MB
    const maxFileSize = 100 * 1024 * 1024;

    if (file.size === 0) {
        uploadMessage.textContent = "The selected file is empty.";
        return;
    }

    if (file.size > maxFileSize) {
        uploadMessage.textContent = "The audio file is too large. Please choose a file smaller than 100 MB.";
        return;
    }

    // Create a local preview so the user can listen before transcription.
    clearAudioPreview();
    selectedAudioFile = file;
    selectedAudioObjectUrl = URL.createObjectURL(file);
    audioPreviewPlayer.src = selectedAudioObjectUrl;
    audioPreview.hidden = false;
    audioPreviewPlayer.load();

    uploadFileName.textContent = file.name;
    uploadFileInfo.textContent = `${formatFileSize(file.size)} · Ready to transcribe`;

    uploadDropzone.classList.add("has-file");

    uploadButton.disabled = connectionLabel.textContent !== "CONNECTED";
    removeAudioButton.disabled = false;

    uploadMessage.textContent = "";

    resetUploadProgress();
}

// Convert decoded browser audio to mono Float32 samples
function decodeToMono(audioBuffer) {
    const channelCount = audioBuffer.numberOfChannels;
    const length = audioBuffer.length;

    const mono = new Float32Array(length);

    if (channelCount === 1) {
        mono.set(audioBuffer.getChannelData(0));
        return mono;
    }

    for (let channel = 0; channel < channelCount; channel++) {
        const channelData = audioBuffer.getChannelData(channel);

        for (let i = 0; i < length; i++) {
            mono[i] += channelData[i] / channelCount;
        }
    }

    return mono;
}

// Process uploaded audio in 3-second windows with 0.5-second overlap
async function transcribeUploadedAudio() {
    if (!selectedAudioFile || isRecording || isProcessing) return;

    isProcessing = true;
    isUploading = true;

    uploadButton.disabled = true;
    removeAudioButton.disabled = true;
    audioFileInput.disabled = true;

    recordButton.disabled = true;
    clearButton.disabled = true;

    uploadMessage.textContent = "Decoding audio in your browser...";

    liveIndicator.classList.remove("active");
    liveIndicator.innerHTML = "<span></span> UPLOADING";

    recordStatus.textContent = "Preparing uploaded audio...";
    recordHint.textContent = "Please keep this page open while the audio is processed";

    // Start a fresh transcript for this upload
    finalTranscript = "";
    transcript.textContent = "Processing uploaded audio...";

    let temporaryAudioContext = null;

    try {
        const fileBuffer = await selectedAudioFile.arrayBuffer();

        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (!AudioContextClass) {
            throw new Error("This browser does not support audio decoding. Please use a recent version of Chrome or Edge.");
        }

        temporaryAudioContext = new AudioContextClass();
        if (temporaryAudioContext.state === "suspended") {
            await temporaryAudioContext.resume();
        }

        let decodedAudio;
        try {
            decodedAudio = await temporaryAudioContext.decodeAudioData(
                fileBuffer.slice(0)
            );
        } catch (decodeError) {
            throw new Error("The browser cannot decode this audio format. Try WAV, MP3, or M4A, then upload again.");
        }

        const monoAudio = decodeToMono(decodedAudio);
        const sampleRate = decodedAudio.sampleRate;

        if (!monoAudio.length || !sampleRate) {
            throw new Error("The selected audio file contains no readable audio.");
        }

        const windowSamples = Math.floor(
            sampleRate * CHUNK_DURATION
        );

        const overlapSamples = Math.floor(
            sampleRate * CHUNK_OVERLAP
        );

        const strideSamples = windowSamples - overlapSamples;

        // Build chunk positions first so the progress counter always matches
        // the number of requests. Keep the 0.5-second overlap and avoid sending
        // a tiny trailing fragment that adds almost no new audio.
        const chunkStarts = [0];
        let nextStart = 0;

        while (
            nextStart + windowSamples < monoAudio.length - overlapSamples
        ) {
            nextStart += strideSamples;
            chunkStarts.push(nextStart);
        }

        const totalChunks = chunkStarts.length;
        let completedChunks = 0;

        uploadMessage.textContent = "Audio decoded successfully. Starting transcription...";

        setUploadProgress(
            0,
            "Transcribing audio...",
            `0 of ${totalChunks} segments processed`
        );

        for (const start of chunkStarts) {
            const end = Math.min(
                start + windowSamples,
                monoAudio.length
            );

            const audioSegment = monoAudio.slice(start, end);

            if (audioSegment.length === 0) break;

            const wavBlob = createWavBlob(
                [audioSegment],
                sampleRate
            );

            const result = await sendChunkToBackend(wavBlob);

            if (result) {
                updateTranscript(result);
            }

            completedChunks++;

            const progress = (
                completedChunks / totalChunks
            ) * 100;

            setUploadProgress(
                progress,
                progress >= 100
                    ? "Finishing transcription..."
                    : "Transcribing audio...",
                `${completedChunks} of ${totalChunks} segments processed`
            );
        }

        if (!finalTranscript) {
            transcript.textContent = "No speech recognized in this audio.";
        }

        setUploadProgress(
            100,
            "Transcription completed",
            `${completedChunks} of ${totalChunks} segments processed`
        );

        uploadMessage.textContent = "Your audio has been transcribed successfully.";

        recordStatus.textContent = "Transcription completed";
        recordHint.textContent = "You can upload another file or use the microphone";

    } catch (error) {
        console.error("Audio upload transcription error:", error);

        uploadMessage.textContent = error.message ||
            "Unable to process this audio file.";

        recordStatus.textContent = "Audio transcription failed";
        recordHint.textContent = "Try another audio file or check the browser-supported formats";

        if (!finalTranscript) {
            transcript.textContent = "Transcription could not be completed.";
        }

    } finally {
        if (
            temporaryAudioContext &&
            temporaryAudioContext.state !== "closed"
        ) {
            await temporaryAudioContext.close().catch(error => {
                console.warn("AudioContext close error:", error);
            });
        }

        isUploading = false;
        isProcessing = false;

        // Keep the preview available after transcription, but stop playback.
        audioPreviewPlayer.pause();

        audioFileInput.disabled = false;

        uploadButton.disabled = !selectedAudioFile;
        removeAudioButton.disabled = !selectedAudioFile;

        recordButton.disabled = connectionLabel.textContent !== "CONNECTED";
        clearButton.disabled = false;

        liveIndicator.classList.remove("active");
        liveIndicator.innerHTML = "<span></span> READY";
    }
}

// File picker
audioFileInput.addEventListener("change", event => {
    handleAudioFile(event.target.files[0]);
});

// Upload button
uploadButton.addEventListener(
    "click",
    transcribeUploadedAudio
);

// Remove selected audio
removeAudioButton.addEventListener("click", () => {
    if (!isProcessing) {
        resetSelectedAudio();
    }
});

// Drag and drop support
uploadDropzone.addEventListener("dragover", event => {
    event.preventDefault();

    if (!isProcessing) {
        uploadDropzone.classList.add("drag-over");
    }
});

uploadDropzone.addEventListener("dragleave", () => {
    uploadDropzone.classList.remove("drag-over");
});

uploadDropzone.addEventListener("drop", event => {
    event.preventDefault();

    uploadDropzone.classList.remove("drag-over");

    handleAudioFile(event.dataTransfer.files[0]);
});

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

window.addEventListener("pagehide", () => {
    if (selectedAudioObjectUrl) {
        URL.revokeObjectURL(selectedAudioObjectUrl);
        selectedAudioObjectUrl = null;
    }
});
