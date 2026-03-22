const express = require('express');
const { getDatabase } = require('../services/firebase');

const router = express.Router();

/**
 * PUT /api/users/:uid/fcm-token
 * Updates a user's FCM token (called when app gets a new token).
 */
router.put('/:uid/fcm-token', async (req, res) => {
  const { uid } = req.params;
  const { token } = req.body;

  if (!token) {
    return res.status(400).json({ error: 'token is required' });
  }

  try {
    const db = getDatabase();
    if (!db) return res.status(503).json({ error: 'Database not available' });

    await db.ref(`users/${uid}/fcmToken`).set(token);
    res.json({ success: true });
  } catch (error) {
    res.status(500).json({ error: 'Failed to update token' });
  }
});

/**
 * GET /api/users/:uid/online-status
 * Returns a user's current online status.
 */
router.get('/:uid/online-status', async (req, res) => {
  const { uid } = req.params;

  try {
    const db = getDatabase();
    if (!db) return res.status(503).json({ error: 'Database not available' });

    const snapshot = await db.ref(`users/${uid}/isOnline`).get();
    res.json({ uid, isOnline: snapshot.val() === true });
  } catch (error) {
    res.status(500).json({ error: 'Failed to get status' });
  }
});

module.exports = router;
