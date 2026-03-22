# Add project specific ProGuard rules here.

# Firebase
-keep class com.google.firebase.** { *; }
-keep class com.google.android.gms.** { *; }

# WebRTC
-keep class org.webrtc.** { *; }

# MediaPipe
-keep class com.google.mediapipe.** { *; }

# TensorFlow Lite
-keep class org.tensorflow.lite.** { *; }

# Gson
-keep class com.google.gson.** { *; }
-keepattributes Signature
-keepattributes *Annotation*

# Models (must not be obfuscated for Firebase deserialization)
-keep class com.deafvideochat.models.** { *; }

# Lottie
-keep class com.airbnb.lottie.** { *; }

# Glide
-keep public class * implements com.bumptech.glide.module.GlideModule
-keep public class * extends com.bumptech.glide.module.AppGlideModule
-keep public enum com.bumptech.glide.load.ImageHeaderParser$** { **[] $VALUES; public *; }

# Kotlin coroutines
-keepclassmembernames class kotlinx.** { volatile <fields>; }
