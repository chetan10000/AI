package com.deafvideochat.home

import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import com.bumptech.glide.Glide
import com.deafvideochat.R
import com.deafvideochat.databinding.ActivityProfileBinding
import com.deafvideochat.models.User

class ProfileActivity : AppCompatActivity() {

    private lateinit var binding: ActivityProfileBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityProfileBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setSupportActionBar(binding.toolbar)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)

        val user = intent.getParcelableExtra<User>("user") ?: return
        displayUserProfile(user)
    }

    private fun displayUserProfile(user: User) {
        binding.tvName.text = user.name
        binding.tvEmail.text = user.email
        binding.tvUserType.text = if (user.isDeaf)
            getString(R.string.deaf_user) else getString(R.string.hearing_user)
        binding.tvSignLanguage.text = user.preferredSignLanguage
        binding.tvSpokenLanguage.text = user.preferredSpokenLanguage
        binding.tvStatus.text = if (user.isOnline)
            getString(R.string.online) else getString(R.string.offline)

        if (user.photoUrl.isNotEmpty()) {
            Glide.with(this)
                .load(user.photoUrl)
                .placeholder(R.drawable.ic_person_placeholder)
                .circleCrop()
                .into(binding.ivAvatar)
        }
    }

    override fun onSupportNavigateUp(): Boolean {
        onBackPressedDispatcher.onBackPressed()
        return true
    }
}
