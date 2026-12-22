import { initializeApp } from 'firebase/app';
import {
  getAuth,
  createUserWithEmailAndPassword,
  signInWithEmailAndPassword,
  signOut,
  onAuthStateChanged,
  GoogleAuthProvider,
  signInWithPopup,
} from 'firebase/auth';

const firebaseConfig = {
  apiKey: (import.meta.env.VITE_FIREBASE_API_KEY || '').trim(),
  authDomain: (import.meta.env.VITE_FIREBASE_AUTH_DOMAIN || '').trim(),
  projectId: (import.meta.env.VITE_FIREBASE_PROJECT_ID || '').trim(),
  storageBucket: (import.meta.env.VITE_FIREBASE_STORAGE_BUCKET || '').trim(),
  messagingSenderId: (import.meta.env.VITE_FIREBASE_MESSAGING_SENDER_ID || '').trim(),
  appId: (import.meta.env.VITE_FIREBASE_APP_ID || '').trim(),
};

export const isFirebaseConfigured = Boolean(
  firebaseConfig.apiKey
  && typeof firebaseConfig.apiKey === 'string'
  && !firebaseConfig.apiKey.includes('your_')
  && firebaseConfig.projectId
  && !firebaseConfig.projectId.includes('your_')
);

let app = null;
let auth = null;
let googleProvider = null;

if (isFirebaseConfigured) {
  try {
    app = initializeApp(firebaseConfig);
    auth = getAuth(app);
    googleProvider = new GoogleAuthProvider();
  } catch (err) {
    console.warn('Firebase initialization failed, running in guest/offline mode:', err);
    auth = null;
    googleProvider = null;
  }
}

function getFriendlyErrorMessage(error) {
  if (!error) return 'An unknown error occurred.';
  const msg = error.message || '';
  if (msg.includes('Database is closing') || msg.includes('closing/hidden')) {
    return 'Browser storage refreshed. Please click Continue with Google once more.';
  }
  switch (error.code || '') {
    case 'auth/configuration-not-found':
      return 'Sign-in method is disabled in Firebase Console.';
    case 'auth/email-already-in-use':
      return 'This email is already registered. Please sign in instead.';
    case 'auth/invalid-email':
      return 'Please enter a valid email address.';
    case 'auth/weak-password':
      return 'Password should be at least 6 characters long.';
    case 'auth/user-not-found':
    case 'auth/wrong-password':
    case 'auth/invalid-credential':
      return 'Invalid email or password. Please try again.';
    case 'auth/too-many-requests':
      return 'Too many attempts. Please try again later.';
    case 'auth/popup-closed-by-user':
      return 'Google sign-in popup was closed before completing sign-in.';
    case 'auth/cancelled-popup-request':
      return 'Sign-in request cancelled.';
    default:
      return error.message || 'Authentication failed. Please try again.';
  }
}

export function onAuthStateChange(callback) {
  if (!auth) {
    callback(null);
    return () => {};
  }
  return onAuthStateChanged(auth, callback);
}

export async function signInWithGoogle() {
  if (!auth || !googleProvider) {
    return { user: null, error: 'Firebase authentication is not configured.' };
  }
  try {
    const result = await signInWithPopup(auth, googleProvider);
    return { user: result.user, error: null };
  } catch (error) {
    return { user: null, error: getFriendlyErrorMessage(error) };
  }
}

export async function loginUser(email, password) {
  if (!auth) {
    return { user: null, error: 'Firebase authentication is not configured.' };
  }
  try {
    const cred = await signInWithEmailAndPassword(auth, email, password);
    return { user: cred.user, error: null };
  } catch (error) {
    return { user: null, error: getFriendlyErrorMessage(error) };
  }
}

export async function registerUser(email, password) {
  if (!auth) {
    return { user: null, error: 'Firebase authentication is not configured.' };
  }
  try {
    const cred = await createUserWithEmailAndPassword(auth, email, password);
    return { user: cred.user, error: null };
  } catch (error) {
    return { user: null, error: getFriendlyErrorMessage(error) };
  }
}

export async function logoutUser() {
  if (!auth) return { error: null };
  try {
    await signOut(auth);
    return { error: null };
  } catch (error) {
    return { error: getFriendlyErrorMessage(error) };
  }
}
