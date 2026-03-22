# SignBridge — Deaf Video Chat App

A full Android video chat application that bridges communication between **deaf/hard-of-hearing** and **hearing** users using real-time AI translation.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DEAF USER (Android)                          │
│  Camera → MediaPipe Hand Detection → Sign Classifier → Firebase DB  │
│                    ↑ Sign Avatar (animated) ←                       │
└─────────────────────────────────────────────────────────────────────┘
                              ↕ WebRTC (P2P video/audio)
                              ↕ Firebase Realtime DB (signaling)
┌─────────────────────────────────────────────────────────────────────┐
│                      HEARING USER (Android)                         │
│  Microphone → Android STT → Firebase DB → Sign Avatar (deaf user)  │
│              ↑ Remote video of deaf person + captions               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Features

| Feature | Description |
|---|---|
| **Video Calling** | WebRTC P2P via Firebase signaling |
| **Sign → Text** | MediaPipe Holistic + custom gesture classifier |
| **Speech → Sign Avatar** | STT + animated 3D stick-figure avatar |
| **Multi-language** | 10 spoken languages, 6 sign languages |
| **Deaf Mode UI** | Avatar in full screen, self-view as PiP |
| **Push Notifications** | FCM for incoming calls |
| **Flash Alerts** | Camera LED flash for incoming calls (deaf accessibility) |
| **Live Subtitles** | Real-time caption bar during calls |
| **Firebase Auth** | Email/password authentication |
| **Online Presence** | Live online/offline status |

---

## Project Structure

```
DeafVideoChat/
├── android/                          # Android application (Kotlin)
│   └── app/src/main/
│       ├── java/com/deafvideochat/
│       │   ├── SplashActivity.kt     # Entry point + auth check
│       │   ├── DeafVideoChatApp.kt   # Application class
│       │   ├── auth/
│       │   │   ├── LoginActivity.kt
│       │   │   └── RegisterActivity.kt
│       │   ├── home/
│       │   │   ├── HomeActivity.kt   # Contacts list
│       │   │   ├── ContactsAdapter.kt
│       │   │   └── ProfileActivity.kt
│       │   ├── call/
│       │   │   ├── VideoCallActivity.kt    # Main call screen (PiP layout)
│       │   │   ├── IncomingCallActivity.kt # Ringing screen
│       │   │   ├── WebRTCManager.kt        # P2P video/audio engine
│       │   │   ├── SignLanguageDetector.kt # MediaPipe sign detection
│       │   │   └── SpeechRecognitionManager.kt
│       │   ├── avatar/
│       │   │   └── SignAvatarRenderer.kt   # Animated signing avatar
│       │   ├── settings/
│       │   │   └── SettingsActivity.kt
│       │   ├── services/
│       │   │   ├── FCMService.kt     # Push notifications
│       │   │   └── CallService.kt    # Foreground call service
│       │   ├── models/
│       │   │   ├── User.kt
│       │   │   └── CallSession.kt
│       │   └── utils/
│       │       └── Extensions.kt
│       └── res/                      # Layouts, drawables, strings
│
└── backend/                          # Node.js API server
    └── src/
        ├── index.js                  # Express server
        ├── services/firebase.js      # Firebase Admin SDK
        └── routes/
            ├── calls.js              # Call management + FCM push
            ├── notifications.js      # Push notification endpoints
            ├── translation.js        # Sign/speech translation API
            └── users.js              # User management
```

---

## Setup Instructions

### 1. Firebase Setup

1. Create a project at [firebase.google.com](https://firebase.google.com)
2. Enable **Authentication** → Email/Password
3. Enable **Realtime Database** (start in test mode)
4. Enable **Cloud Messaging** (FCM)
5. Download `google-services.json` → place in `android/app/`
6. Download service account key → place as `backend/service-account.json`
7. Apply database rules from `backend/firebase.rules.json`

### 2. Android Setup

```bash
cd android

# Open in Android Studio or build via Gradle
./gradlew assembleDebug

# Install on device
./gradlew installDebug
```

**Required:**
- Android Studio Hedgehog or newer
- Min API 26 (Android 8.0)
- Physical device recommended (camera/mic required)

**Download MediaPipe models** and place in `android/app/src/main/assets/`:
- `hand_landmarker.task` — from [MediaPipe releases](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- `pose_landmarker_lite.task` — from [MediaPipe releases](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker)

### 3. Backend Setup

```bash
cd backend
npm install

# Configure environment
cp .env.example .env
# Edit .env with your Firebase credentials

npm run dev     # Development
npm start       # Production
```

### 4. Optional: Custom Sign Language Model

Replace the rule-based `matchSignFromFeatures()` in `SignLanguageDetector.kt` with a real TFLite model:

1. Train a model on ASL datasets (e.g., [WLASL](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed))
2. Export to TFLite format
3. Place `sign_classifier.tflite` in `android/app/src/main/assets/`
4. Update `SignLanguageDetector.kt` to use `TensorFlowLite Interpreter`

---

## Call Flow Diagram

```
Deaf User presses Call
        │
        ▼
Create CallSession in Firebase DB
        │
        ▼
Backend sends FCM push → Hearing User's device
        │
        ▼
Hearing User sees IncomingCallActivity
        │
Hearing User accepts ──────────────────────────────────┐
        │                                               │
        ▼                                               ▼
VideoCallActivity (outgoing)            VideoCallActivity (incoming)
WebRTC: create offer → Firebase         WebRTC: read offer → create answer

        ICE candidates exchanged via Firebase DB

        ◄──────── P2P Video/Audio Connected ────────►

Deaf User's view:                    Hearing User's view:
┌──────────────────────┐             ┌──────────────────────┐
│  Sign Avatar (full)  │             │  Deaf person camera  │
│  (shows hearing      │             │  (full screen)       │
│  person's speech     │             │                      │
│  as sign language)   │             │  [They signed: HELLO]│
│              ┌─────┐ │             │              ┌─────┐ │
│              │ You │ │             │              │ You │ │
│              └─────┘ │             │              └─────┘ │
└──────────────────────┘             └──────────────────────┘
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Mobile | Kotlin, Android SDK 34 |
| Video P2P | WebRTC (via LiveKit Android SDK) |
| Signaling | Firebase Realtime Database |
| Sign Detection | MediaPipe Hand/Pose Landmarker |
| Sign Classification | Geometric feature matching (→ TFLite in production) |
| Speech-to-Text | Android SpeechRecognizer API |
| Push Notifications | Firebase Cloud Messaging (FCM) |
| Avatar Rendering | Custom `SignAvatarView` (Canvas 2D, keyframe animation) |
| Auth | Firebase Authentication |
| Backend | Node.js + Express |
| Backend DB | Firebase Admin SDK |

---

## Roadmap

- [ ] 3D skeletal avatar with BVH animation data
- [ ] On-device TFLite sign language classifier
- [ ] Fingerspelling (A-Z letter detection)
- [ ] Sentence-level NLP for more natural sign sequences
- [ ] Group video calls (3+ participants)
- [ ] Call recording + transcript export
- [ ] Emotion detection from facial expressions
- [ ] SOS emergency quick-send mode
- [ ] Tablet / landscape layout
