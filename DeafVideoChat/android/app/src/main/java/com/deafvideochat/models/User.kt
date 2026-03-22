package com.deafvideochat.models

import android.os.Parcelable
import kotlinx.parcelize.Parcelize

@Parcelize
data class User(
    val uid: String = "",
    val name: String = "",
    val email: String = "",
    val phone: String = "",
    val photoUrl: String = "",
    val isDeaf: Boolean = false,
    val preferredSignLanguage: String = "ASL",   // ASL, BSL, ISL
    val preferredSpokenLanguage: String = "en",  // BCP-47 language code
    val fcmToken: String = "",
    val isOnline: Boolean = false,
    val lastSeen: Long = 0L,
    val status: String = ""
) : Parcelable
