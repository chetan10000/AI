const express = require('express');
const Joi = require('joi');
const { getDatabase, sendPushNotification } = require('../services/firebase');
const { validateRequest } = require('../middleware/validate');

const router = express.Router();

const initiateCallSchema = Joi.object({
  callId: Joi.string().required(),
  callerId: Joi.string().required(),
  callerName: Joi.string().required(),
  callerPhoto: Joi.string().uri().allow('').optional(),
  receiverId: Joi.string().required(),
  callerIsDeaf: Joi.boolean().default(false)
});

/**
 * POST /api/calls/initiate
 * Notifies receiver of an incoming call via FCM push notification.
 * This supplements Firebase Realtime DB listener as a reliable fallback.
 */
router.post('/initiate', validateRequest(initiateCallSchema), async (req, res) => {
  const { callId, callerId, callerName, callerPhoto, receiverId, callerIsDeaf } = req.body;

  try {
    const db = getDatabase();
    if (!db) {
      return res.status(503).json({ error: 'Database not available' });
    }

    // Get receiver's FCM token
    const userSnapshot = await db.ref(`users/${receiverId}`).get();
    if (!userSnapshot.exists()) {
      return res.status(404).json({ error: 'Receiver not found' });
    }

    const receiver = userSnapshot.val();
    const fcmToken = receiver.fcmToken;

    if (!fcmToken) {
      return res.status(200).json({
        success: true,
        message: 'Call initiated (no FCM token, relying on realtime DB)'
      });
    }

    // Send FCM notification
    await sendPushNotification({
      token: fcmToken,
      title: `📞 Incoming Call from ${callerName}`,
      body: callerIsDeaf
        ? 'Deaf video call - Sign language enabled'
        : 'Video call',
      data: {
        type: 'incoming_call',
        callId,
        callerId,
        callerName,
        callerPhoto: callerPhoto || '',
        callerIsDeaf: String(callerIsDeaf)
      }
    });

    res.json({ success: true, message: 'Call notification sent' });
  } catch (error) {
    console.error('Error initiating call:', error);
    res.status(500).json({ error: 'Failed to send call notification' });
  }
});

/**
 * POST /api/calls/end
 * Notifies the other party that the call has ended.
 */
router.post('/end', async (req, res) => {
  const { callId, targetUserId } = req.body;

  if (!callId || !targetUserId) {
    return res.status(400).json({ error: 'callId and targetUserId required' });
  }

  try {
    const db = getDatabase();
    if (!db) return res.status(503).json({ error: 'Database not available' });

    const userSnapshot = await db.ref(`users/${targetUserId}`).get();
    const fcmToken = userSnapshot.val()?.fcmToken;

    if (fcmToken) {
      await sendPushNotification({
        token: fcmToken,
        title: 'Call Ended',
        body: 'The video call has ended.',
        data: { type: 'call_ended', callId }
      });
    }

    // Update call status in DB
    await db.ref(`calls/${callId}/status`).set('ENDED');
    await db.ref(`calls/${callId}/endTime`).set(Date.now());

    res.json({ success: true });
  } catch (error) {
    console.error('Error ending call:', error);
    res.status(500).json({ error: 'Failed to end call' });
  }
});

/**
 * GET /api/calls/:callId
 * Retrieves call session data.
 */
router.get('/:callId', async (req, res) => {
  const { callId } = req.params;

  try {
    const db = getDatabase();
    if (!db) return res.status(503).json({ error: 'Database not available' });

    const snapshot = await db.ref(`calls/${callId}`).get();
    if (!snapshot.exists()) {
      return res.status(404).json({ error: 'Call not found' });
    }

    res.json(snapshot.val());
  } catch (error) {
    console.error('Error getting call:', error);
    res.status(500).json({ error: 'Failed to get call' });
  }
});

module.exports = router;
