package com.deafvideochat.auth

import android.content.Intent
import android.os.Bundle
import android.view.View
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.deafvideochat.R
import com.deafvideochat.databinding.ActivityRegisterBinding
import com.deafvideochat.home.HomeActivity
import com.deafvideochat.models.SupportedLanguages
import com.deafvideochat.models.SupportedSignLanguages
import com.deafvideochat.models.User
import com.deafvideochat.utils.showSnackbar
import com.deafvideochat.utils.validateEmail
import com.deafvideochat.utils.validatePassword
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.database.FirebaseDatabase
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await

class RegisterActivity : AppCompatActivity() {

    private lateinit var binding: ActivityRegisterBinding
    private val auth by lazy { FirebaseAuth.getInstance() }
    private val db by lazy { FirebaseDatabase.getInstance().reference }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityRegisterBinding.inflate(layoutInflater)
        setContentView(binding.root)
        setupSpinners()
        setupClickListeners()
    }

    private fun setupSpinners() {
        // Spoken language spinner
        val spokenLangs = SupportedLanguages.list.map { "${it.name} (${it.nativeName})" }
        val langAdapter = android.widget.ArrayAdapter(
            this, android.R.layout.simple_spinner_item, spokenLangs
        )
        langAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        binding.spinnerLanguage.adapter = langAdapter

        // Sign language spinner
        val signLangs = SupportedSignLanguages.list.map { it.name }
        val signAdapter = android.widget.ArrayAdapter(
            this, android.R.layout.simple_spinner_item, signLangs
        )
        signAdapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        binding.spinnerSignLanguage.adapter = signAdapter
    }

    private fun setupClickListeners() {
        binding.btnRegister.setOnClickListener { attemptRegister() }
        binding.tvLogin.setOnClickListener { finish() }

        // Toggle sign language spinner visibility based on deaf toggle
        binding.switchDeaf.setOnCheckedChangeListener { _, isChecked ->
            binding.layoutSignLanguage.visibility =
                if (isChecked) View.VISIBLE else View.GONE
        }
    }

    private fun attemptRegister() {
        val name = binding.etName.text.toString().trim()
        val email = binding.etEmail.text.toString().trim()
        val password = binding.etPassword.text.toString()
        val confirmPassword = binding.etConfirmPassword.text.toString()
        val isDeaf = binding.switchDeaf.isChecked

        var valid = true

        if (name.length < 2) {
            binding.tilName.error = getString(R.string.error_name_too_short)
            valid = false
        } else {
            binding.tilName.error = null
        }

        if (!validateEmail(email)) {
            binding.tilEmail.error = getString(R.string.error_invalid_email)
            valid = false
        } else {
            binding.tilEmail.error = null
        }

        if (!validatePassword(password)) {
            binding.tilPassword.error = getString(R.string.error_invalid_password)
            valid = false
        } else {
            binding.tilPassword.error = null
        }

        if (password != confirmPassword) {
            binding.tilConfirmPassword.error = getString(R.string.error_passwords_mismatch)
            valid = false
        } else {
            binding.tilConfirmPassword.error = null
        }

        if (!valid) return

        setLoading(true)

        val spokenLangCode = SupportedLanguages.list[binding.spinnerLanguage.selectedItemPosition].code
        val signLangCode = SupportedSignLanguages.list[binding.spinnerSignLanguage.selectedItemPosition].code

        lifecycleScope.launch {
            try {
                val result = auth.createUserWithEmailAndPassword(email, password).await()
                val uid = result.user!!.uid

                val user = User(
                    uid = uid,
                    name = name,
                    email = email,
                    isDeaf = isDeaf,
                    preferredSpokenLanguage = spokenLangCode,
                    preferredSignLanguage = signLangCode
                )

                db.child("users").child(uid).setValue(user).await()

                startActivity(Intent(this@RegisterActivity, HomeActivity::class.java))
                finishAffinity()
            } catch (e: Exception) {
                binding.root.showSnackbar(e.message ?: getString(R.string.error_register_failed))
                setLoading(false)
            }
        }
    }

    private fun setLoading(loading: Boolean) {
        binding.progressBar.visibility = if (loading) View.VISIBLE else View.GONE
        binding.btnRegister.isEnabled = !loading
    }
}
