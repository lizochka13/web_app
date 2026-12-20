import { FaceLandmarker, GestureRecognizer, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const video = document.getElementById("webcam");
const memeOverlay = document.getElementById("memeOverlay");
const txtMood = document.getElementById("txtMood");
const loadingBadge = document.getElementById("loadingBadge");

const NEED_FRAMES = 4;
const PROFILE_MIN = 0.12;
const MIN_EMOTION_SCORE = 0.15;

let faceLandmarker, gestureRecognizer, memesMap = {};
let fon = {}, lastBlendshapes = null;
let nowState = "neutral", candidate = "neutral", steady = 0;
let isPaused = false, useFrontCam = true, lastVideoTime = -1;
let lastTimestampMs = 0;
function fingers(dots) {
    const wrist = dots[0];
    const ends =[8, 12, 16, 20];
    const joints =[6, 10, 14, 18];
    let count = 0;
    for (let i = 0; i < 4; i++) {
        const lenEnd = Math.hypot(dots[ends[i]].x - wrist.x, dots[ends[i]].y - wrist.y);
        const lenJoint = Math.hypot(dots[joints[i]].x - wrist.x, dots[joints[i]].y - wrist.y);
        if (lenEnd > lenJoint * 1.15) count++;
    }
    return count;
}

function setRandomMeme(state) {
    const list = memesMap[state];
    if (list && list.length > 0) {
        const file = list[Math.floor(Math.random() * list.length)];
        memeOverlay.src = `memes/${state}/${file}`;
        memeOverlay.style.display = "block";
    }
}

async function init() {
    try {
        const resp = await fetch("memes.json");
        memesMap = await resp.json();

        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
        );
        faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: "models/face_landmarker.task",
                delegate: "CPU"
            },
            runningMode: "VIDEO",
            numFaces: 1,
            outputFaceBlendshapes: true
        });
        gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: "models/gesture_recognizer.task",
                delegate: "CPU"
            },
            runningMode: "VIDEO",
            numHands: 1, // На мобильном Safari 1 рука работает в 2 раза стабильнее и быстрее
            minHandDetectionConfidence: 0.7,
            minHandPresenceConfidence: 0.7
        });

        await startCamera();
        loadingBadge.style.display = "none";
        txtMood.textContent = "MOOD: NEUTRAL";
        setRandomMeme("neutral");
        requestAnimationFrame(predictLoop);
    } catch (err) {
        loadingBadge.innerHTML = `⚠️ Ошибка запуска:<br><small>${err.message}</small>`;
    }
}

async function startCamera() {
    if (video.srcObject) {
        video.srcObject.getTracks().forEach(t => t.stop());
    }
    const stream = await navigator.mediaDevices.getUserMedia({
        video: {
            facingMode: useFrontCam ? "user" : "environment",
            width: { ideal: 640 },
            height: { ideal: 480 }
        },
        audio: false
    });
    video.srcObject = stream;
    video.classList.toggle("back-cam", !useFrontCam);
    await video.play();
}

function predictLoop() {
    if (!isPaused && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        let nowMs = Math.floor(performance.now());
        if (nowMs <= lastTimestampMs) {
            nowMs = lastTimestampMs + 1;
        }
        lastTimestampMs = nowMs;
        try {
            const faceRes = faceLandmarker.detectForVideo(video, nowMs);
            const handRes = gestureRecognizer.recognizeForVideo(video, nowMs);

            let calcState = "";
            let leftH = 0.25, rightH = 0.75, upH = 0.2, botH = 0.8, hw = 0.5, noseRatio = 0.5;
            const getX = p => useFrontCam ? (1 - p.x) : p.x;

            if (faceRes.faceLandmarks && faceRes.faceLandmarks.length > 0) {
                const dots = faceRes.faceLandmarks[0];
                const xs = dots.map(d => getX(d));
                const ys = dots.map(d => d.y);
                leftH = Math.min(...xs);
                rightH = Math.max(...xs);
                upH = Math.min(...ys);
                botH = Math.max(...ys);
                hw = rightH - leftH;
                if (hw > 0) noseRatio = (getX(dots[1]) - leftH) / hw;
            }

            const hands = handRes.landmarks || [];
            if (hands.length > 0 && hw > 0) {
                const sideWrist = Math.abs((leftH + rightH) / 2 - getX(hands[0][0])) / hw;

                if (hands.length === 2) {
                    const h1x = getX(hands[0][9]), h1y = hands[0][9].y;
                    const h2x = getX(hands[1][9]), h2y = hands[1][9].y;
                    if (h1x > leftH - hw * 0.25 && h1x < rightH + hw * 0.25 && h1y > upH && h1y < botH &&
                        h2x > leftH - hw * 0.25 && h2x < rightH + hw * 0.25 && h2y > upH && h2y < botH) {
                        calcState = "facepalm";
                    } else if (Math.hypot(h1x - h2x, h1y - h2y) < hw * 0.6 &&
                            h1y > botH - hw * 0.15 && h2y > botH - hw * 0.15) {
                        calcState = "hands_together";
                    } else if (fingers(hands[0]) === 4 && fingers(hands[1]) === 4 && Math.abs(h1x - h2x) > hw) {
                        calcState = "dont_know";
                    } else if (fingers(hands[0]) === 1 && fingers(hands[1]) === 1) {
                        calcState = "point_two";
                    }
                } else if (hands.length === 1) {
                    const h = hands[0];
                    const fc = fingers(h);
                    const hx = getX(h[9]), hy = h[9].y;

                    if (fc === 0 && (Math.abs(hx - leftH) < hw * 0.35 || Math.abs(hx - rightH) < hw * 0.35) &&
                        hy > (upH + botH) / 2 && hy < botH + hw * 0.25) {
                        calcState = "bored_cheek";
                    } else if (fc === 0) {
                        calcState = "gesture_fist";
                    } else if (sideWrist > 1.2 && fc >= 1) {
                        calcState = "point_back";
                    } else if (fc === 1) {
                        const tipX = getX(h[8]), tipY = h[8].y;
                        const baseX = getX(h[5]), baseY = h[5].y;
                        if (tipX > leftH - hw * 0.1 && tipX < rightH + hw * 0.1 &&
                            Math.abs(tipY - botH) < hw * 0.3 && Math.abs(tipX - baseX) > Math.abs(tipY - baseY)) {
                            calcState = "thinking_chin";
                        } else if (tipY < upH) {
                            calcState = "point_up";
                        } else {
                            calcState = "point_one";
                        }
                    }
                }
            }

            if (faceRes.faceBlendshapes && faceRes.faceBlendshapes.length > 0) {
                const raw = {};
                faceRes.faceBlendshapes[0].categories.forEach(c => raw[c.categoryName] = c.score);
                lastBlendshapes = raw;

                if (!calcState) {
                    const dfb = {};
                    for (const k in raw) dfb[k] = Math.max(0, raw[k] - (fon[k] || 0));

                    if (noseRatio < PROFILE_MIN || noseRatio > 1 - PROFILE_MIN) {
                        calcState = "profile";
                    } else {
                        const smile = (dfb.mouthSmileLeft + dfb.mouthSmileRight) / 2;
                        const jaw = dfb.jawOpen;
                        const eyesUp = (dfb.eyeLookUpLeft + dfb.eyeLookUpRight) / 2;
                        const scores = {
                            happy: smile,
                            angry: (dfb.browDownLeft + dfb.browDownRight) / 2,
                            sad: dfb.browInnerUp,
                            shock: jaw,
                            confused: Math.abs(dfb.browOuterUpLeft - dfb.browOuterUpRight),
                            happy_open: (smile > MIN_EMOTION_SCORE && jaw > MIN_EMOTION_SCORE) ? ((smile + jaw) / 2) * 1.15 : 0,
                            eyes_up_open: ((eyesUp > 0.08 || dfb.tongueOut > 0.15) && jaw > MIN_EMOTION_SCORE) ? (jaw + eyesUp + dfb.tongueOut) : 0
                        };
                        let best = "neutral", maxVal = MIN_EMOTION_SCORE;
                        for (const [k, v] of Object.entries(scores)) {
                            if (v > maxVal) { maxVal = v; best = k; }
                        }
                        calcState = best;
                    }
                }
            }

            if (calcState) {
                if (calcState === candidate) steady++;
                else { candidate = calcState; steady = 1; }
            }
            if (steady >= NEED_FRAMES && candidate !== nowState) {
                nowState = candidate;
                txtMood.textContent = `MOOD: ${nowState.toUpperCase()}`;
                setRandomMeme(nowState);
            }

            const w = video.clientWidth, h = video.clientHeight;
            const minSide = Math.min(w, h);
            const size = Math.max(minSide * 0.24, Math.min(hw * minSide, minSide * 0.42));
            const mx = Math.max(10, Math.min(leftH * w - size - 10, w - size - 10));
            const my = Math.max(90, Math.min(upH * h, h - size - 120));
            memeOverlay.style.width = `${size}px`;
            memeOverlay.style.height = `${size}px`;
            memeOverlay.style.left = `${mx}px`;
            memeOverlay.style.top = `${my}px`;
        } catch (e) {
                console.warn("Frame skip:", e);
            }
    }
    requestAnimationFrame(predictLoop);
}

document.getElementById("btnCalibrate").onclick = () => {
    if (lastBlendshapes) {
        fon = { ...lastBlendshapes };
        const btn = document.getElementById("btnCalibrate");
        btn.textContent = "✦ Лицо запомнено!";
        setTimeout(() => btn.textContent = "✦ Запомнить лицо", 1500);
    }
};

document.getElementById("btnPause").onclick = () => {
    isPaused = !isPaused;
    txtMood.textContent = isPaused ? "PAUSED 💤" : `MOOD: ${nowState.toUpperCase()}`;
};

document.getElementById("btnFlip").onclick = () => {
    useFrontCam = !useFrontCam;
    startCamera();
};

document.getElementById("btnSnap").onclick = () => {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (useFrontCam) { ctx.translate(canvas.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(video, 0, 0);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    if (memeOverlay.style.display !== "none") {
        const rx = canvas.width / video.clientWidth;
        const ry = canvas.height / video.clientHeight;
        ctx.drawImage(
        memeOverlay,
        parseFloat(memeOverlay.style.left) * rx,
        parseFloat(memeOverlay.style.top) * ry,
        parseFloat(memeOverlay.style.width) * rx,
        parseFloat(memeOverlay.style.height) * ry
        );
    }
    const a = document.createElement("a");
    a.download = "wojak_" + Date.now() + ".png";
    a.href = canvas.toDataURL("image/png");
    a.click();
};
init();
