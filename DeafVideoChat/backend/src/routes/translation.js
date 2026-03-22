const express = require('express');

const router = express.Router();

/**
 * POST /api/translation/text-to-sign
 * Converts text to a list of sign language gesture codes.
 * In production, integrate with a sign language dataset/API.
 *
 * Response shape:
 * { signs: [{ word: string, gestureCode: string, videoUrl?: string }] }
 */
router.post('/text-to-sign', async (req, res) => {
  const { text, signLanguage = 'ASL' } = req.body;

  if (!text) {
    return res.status(400).json({ error: 'text is required' });
  }

  try {
    const words = text.toUpperCase()
      .split(/\s+/)
      .filter(w => w.length > 0);

    // Map words to gesture codes
    // In production: query a real sign language database / ML model
    const signs = words.map(word => ({
      word,
      gestureCode: lookupGestureCode(word, signLanguage),
      videoUrl: getSignVideoUrl(word, signLanguage)
    }));

    res.json({
      success: true,
      text,
      signLanguage,
      signs,
      totalSigns: signs.length
    });
  } catch (error) {
    console.error('Translation error:', error);
    res.status(500).json({ error: 'Translation failed' });
  }
});

/**
 * POST /api/translation/sign-to-text
 * Accepts landmark coordinates and returns recognized sign text.
 * In production: run inference via ML model or delegate to edge device.
 */
router.post('/sign-to-text', async (req, res) => {
  const { landmarks, signLanguage = 'ASL', sessionId } = req.body;

  if (!landmarks || !Array.isArray(landmarks)) {
    return res.status(400).json({ error: 'landmarks array is required' });
  }

  try {
    // Server-side sign classification (placeholder)
    // Real implementation: TFLite/ONNX model inference
    const recognizedText = classifyLandmarks(landmarks, signLanguage);

    res.json({
      success: true,
      text: recognizedText,
      confidence: 0.87,
      signLanguage,
      sessionId
    });
  } catch (error) {
    res.status(500).json({ error: 'Sign classification failed' });
  }
});

/**
 * GET /api/translation/supported-signs/:language
 * Returns the vocabulary of supported signs for a given language.
 */
router.get('/supported-signs/:language', (req, res) => {
  const { language } = req.params;
  const signs = getSupportedSigns(language.toUpperCase());
  res.json({ language, signs, count: signs.length });
});

// --- Helpers ---

const GESTURE_CODES = {
  ASL: {
    'HELLO': 'asl_hello_v1',
    'THANK_YOU': 'asl_thankyou_v1',
    'YES': 'asl_yes_v1',
    'NO': 'asl_no_v1',
    'HELP': 'asl_help_v1',
    'PLEASE': 'asl_please_v1',
    'SORRY': 'asl_sorry_v1',
    'LOVE': 'asl_love_v1',
    'FAMILY': 'asl_family_v1',
    'GOOD': 'asl_good_v1',
    'BAD': 'asl_bad_v1',
    'WATER': 'asl_water_v1',
    'FOOD': 'asl_food_v1',
    'WHERE': 'asl_where_v1',
    'WHAT': 'asl_what_v1',
    'WHO': 'asl_who_v1',
    'WHEN': 'asl_when_v1',
    'HOW': 'asl_how_v1',
    'CALL': 'asl_call_v1',
    'DOCTOR': 'asl_doctor_v1',
    'HOSPITAL': 'asl_hospital_v1',
    'EMERGENCY': 'asl_emergency_v1'
  }
};

function lookupGestureCode(word, signLanguage) {
  const dict = GESTURE_CODES[signLanguage] || GESTURE_CODES.ASL;
  return dict[word] || `fingerspell_${word.toLowerCase()}`;
}

function getSignVideoUrl(word, signLanguage) {
  // Return CDN URL for pre-recorded sign video clips
  // Real implementation would have actual video assets
  const code = lookupGestureCode(word, signLanguage);
  return `https://cdn.example.com/signs/${signLanguage.toLowerCase()}/${code}.mp4`;
}

function getSupportedSigns(language) {
  return Object.keys(GESTURE_CODES[language] || GESTURE_CODES.ASL);
}

function classifyLandmarks(landmarks, signLanguage) {
  // Placeholder: real implementation uses ML model
  // landmarks = array of {x, y, z} for 21 hand landmarks
  if (landmarks.length < 21) return '';

  // Simple heuristic: check if index finger is extended (pointing up)
  const indexTip = landmarks[8];
  const indexBase = landmarks[5];
  const wrist = landmarks[0];

  if (indexTip && indexBase && wrist) {
    if (indexTip.y < indexBase.y && indexTip.y < wrist.y) {
      return 'YES';
    }
  }
  return 'UNKNOWN';
}

module.exports = router;
