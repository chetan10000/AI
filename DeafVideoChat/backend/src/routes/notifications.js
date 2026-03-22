const express = require('express');
const { sendPushNotification, sendMulticastNotification } = require('../services/firebase');

const router = express.Router();

/**
 * POST /api/notifications/send
 * Send a targeted push notification to one user.
 */
router.post('/send', async (req, res) => {
  const { token, title, body, data } = req.body;

  if (!token || !title || !body) {
    return res.status(400).json({ error: 'token, title, and body are required' });
  }

  try {
    const result = await sendPushNotification({ token, title, body, data });
    res.json({ success: true, messageId: result });
  } catch (error) {
    res.status(500).json({ error: 'Failed to send notification', details: error.message });
  }
});

/**
 * POST /api/notifications/broadcast
 * Send notifications to multiple users.
 */
router.post('/broadcast', async (req, res) => {
  const { tokens, title, body, data } = req.body;

  if (!Array.isArray(tokens) || tokens.length === 0 || !title || !body) {
    return res.status(400).json({ error: 'tokens[], title, and body are required' });
  }

  try {
    const result = await sendMulticastNotification({ tokens, title, body, data });
    res.json({
      success: true,
      successCount: result.successCount,
      failureCount: result.failureCount
    });
  } catch (error) {
    res.status(500).json({ error: 'Failed to send notifications', details: error.message });
  }
});

module.exports = router;
