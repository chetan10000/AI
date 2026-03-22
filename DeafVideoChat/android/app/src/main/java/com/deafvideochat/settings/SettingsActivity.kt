package com.deafvideochat.settings

import android.os.Bundle
import android.widget.ArrayAdapter
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.deafvideochat.R
import com.deafvideochat.databinding.ActivitySettingsBinding
import com.deafvideochat.models.SupportedLanguages
import com.deafvideochat.models.SupportedSignLanguages
import com.deafvideochat.models.User
import com.deafvideochat.utils.showSnackbar
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.database.FirebaseDatabase
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await

class SettingsActivity : AppCompatActivity() {

    private lateinit var binding: ActivitySettingsBinding
    private val auth by lazy { FirebaseAuth.getInstance() }
    private val db by lazy { FirebaseDatabase.getInstance().reference }
    private var currentUser: User? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivitySettingsBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setSupportActionBar(binding.toolbar)
        supportActionBar?.setDisplayHomeAsUpEnabled(true)

        setupSpinners()
        loadUserSettings()
        setupSaveButton()
    }

    private fun setupSpinners() {
        val spokenLangs = SupportedLanguages.list.map { "${it.name} (${it.nativeName})" }
        binding.spinnerSpokenLanguage.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_item, spokenLangs
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }

        val signLangs = SupportedSignLanguages.list.map { it.name }
        binding.spinnerSignLanguage.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_item, signLangs
        ).also { it.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
    }

    private fun loadUserSettings() {
        val uid = auth.currentUser?.uid ?: return
        lifecycleScope.launch {
            try {
                val snapshot = db.child("users").child(uid).get().await()
                currentUser = snapshot.getValue(User::class.java) ?: return@launch

                currentUser?.let { user ->
                    binding.etDisplayName.setText(user.name)
                    binding.switchDeafMode.isChecked = user.isDeaf

                    val spokenIndex = SupportedLanguages.list.indexOfFirst {
                        it.code == user.preferredSpokenLanguage
                    }.coerceAtLeast(0)
                    binding.spinnerSpokenLanguage.setSelection(spokenIndex)

                    val signIndex = SupportedSignLanguages.list.indexOfFirst {
                        it.code == user.preferredSignLanguage
                    }.coerceAtLeast(0)
                    binding.spinnerSignLanguage.setSelection(signIndex)

                    binding.switchNotifications.isChecked = true
                    binding.switchFlashAlert.isChecked = false
                    binding.seekbarAvatarSpeed.progress = 50
                }
            } catch (e: Exception) {
                binding.root.showSnackbar(getString(R.string.error_load_settings))
            }
        }
    }

    private fun setupSaveButton() {
        binding.btnSave.setOnClickListener { saveSettings() }
    }

    private fun saveSettings() {
        val uid = auth.currentUser?.uid ?: return
        val name = binding.etDisplayName.text.toString().trim()
        if (name.length < 2) {
            binding.tilDisplayName.error = getString(R.string.error_name_too_short)
            return
        }
        binding.tilDisplayName.error = null

        val spokenLang = SupportedLanguages.list[binding.spinnerSpokenLanguage.selectedItemPosition]
        val signLang = SupportedSignLanguages.list[binding.spinnerSignLanguage.selectedItemPosition]

        lifecycleScope.launch {
            try {
                val updates = mapOf(
                    "name" to name,
                    "isDeaf" to binding.switchDeafMode.isChecked,
                    "preferredSpokenLanguage" to spokenLang.code,
                    "preferredSignLanguage" to signLang.code
                )
                db.child("users").child(uid).updateChildren(updates).await()
                binding.root.showSnackbar(getString(R.string.settings_saved))
            } catch (e: Exception) {
                binding.root.showSnackbar(getString(R.string.error_save_settings))
            }
        }
    }

    override fun onSupportNavigateUp(): Boolean {
        onBackPressedDispatcher.onBackPressed()
        return true
    }
}
