const admin = require('firebase-admin');

let db = null;
let messaging = null;

function initializeFirebase() {
  if (admin.apps.length > 0) return;

  let credential;

  if (process.env.FIREBASE_SERVICE_ACCOUNT_KEY) {
    // Production: use service account key from env variable
    const serviceAccount = JSON.parse(process.env.FIREBASE_SERVICE_ACCOUNT_KEY);
    credential = admin.credential.cert(serviceAccount);
  } else if (process.env.GOOGLE_APPLICATION_CREDENTIALS) {
    // Use application default credentials
    credential = admin.credential.applicationDefault();
  } else {
    // Development: use service account file
    try {
      const serviceAccount = require('../../service-account.json');
      credential = admin.credential.cert(serviceAccount);
    } catch (e) {
      console.warn('⚠️  No Firebase credentials found. FCM notifications will not work.');
      console.warn('   Place service-account.json in the backend root directory.');
      return;
    }
  }

  admin.initializeApp({
    credential,
    databaseURL: process.env.FIREBASE_DATABASE_URL
  });

  db = admin.database();
  messaging = admin.messaging();

  console.log('✅ Firebase Admin initialized');
}

function getDatabase() {
  return db;
}

function getMessaging() {
  return messaging;
}

async function sendPushNotification({ token, title, body, data = {} }) {
  if (!messaging) {
    console.warn('Firebase messaging not initialized');
    return null;
  }

  const message = {
    token,
    notification: { title, body },
    data: Object.fromEntries(
      Object.entries(data).map(([k, v]) => [k, String(v)])
    ),
    android: {
      priority: 'high',
      notification: {
        channelId: 'deaf_video_chat_calls',
        priority: 'max',
        defaultSound: true,
        defaultVibrateTimings: true
      }
    }
  };

  try {
    const response = await messaging.send(message);
    return response;
  } catch (error) {
    console.error('FCM send error:', error.message);
    throw error;
  }
}

async function sendMulticastNotification({ tokens, title, body, data = {} }) {
  if (!messaging || !tokens.length) return null;

  const message = {
    tokens,
    notification: { title, body },
    data: Object.fromEntries(
      Object.entries(data).map(([k, v]) => [k, String(v)])
    ),
    android: { priority: 'high' }
  };

  try {
    return await messaging.sendEachForMulticast(message);
  } catch (error) {
    console.error('FCM multicast error:', error.message);
    throw error;
  }
}

module.exports = {
  initializeFirebase,
  getDatabase,
  getMessaging,
  sendPushNotification,
  sendMulticastNotification
};
