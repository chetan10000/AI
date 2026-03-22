package com.deafvideochat.auth

import android.content.Intent
import android.os.Bundle
import android.view.View
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.deafvideochat.R
import com.deafvideochat.databinding.ActivityLoginBinding
import com.deafvideochat.home.HomeActivity
import com.deafvideochat.utils.showSnackbar
import com.deafvideochat.utils.validateEmail
import com.deafvideochat.utils.validatePassword
import com.google.firebase.auth.FirebaseAuth
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await

class LoginActivity : AppCompatActivity() {

    private lateinit var binding: ActivityLoginBinding
    private val auth by lazy { FirebaseAuth.getInstance() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityLoginBinding.inflate(layoutInflater)
        setContentView(binding.root)
        setupClickListeners()
    }

    private fun setupClickListeners() {
        binding.btnLogin.setOnClickListener { attemptLogin() }
        binding.tvRegister.setOnClickListener {
            startActivity(Intent(this, RegisterActivity::class.java))
        }
        binding.tvForgotPassword.setOnClickListener { handleForgotPassword() }
    }

    private fun attemptLogin() {
        val email = binding.etEmail.text.toString().trim()
        val password = binding.etPassword.text.toString()

        if (!validateEmail(email)) {
            binding.tilEmail.error = getString(R.string.error_invalid_email)
            return
        }
        if (!validatePassword(password)) {
            binding.tilPassword.error = getString(R.string.error_invalid_password)
            return
        }

        binding.tilEmail.error = null
        binding.tilPassword.error = null
        setLoading(true)

        lifecycleScope.launch {
            try {
                auth.signInWithEmailAndPassword(email, password).await()
                startActivity(Intent(this@LoginActivity, HomeActivity::class.java))
                finishAffinity()
            } catch (e: Exception) {
                binding.root.showSnackbar(e.message ?: getString(R.string.error_login_failed))
                setLoading(false)
            }
        }
    }

    private fun handleForgotPassword() {
        val email = binding.etEmail.text.toString().trim()
        if (!validateEmail(email)) {
            binding.tilEmail.error = getString(R.string.error_invalid_email)
            return
        }
        lifecycleScope.launch {
            try {
                auth.sendPasswordResetEmail(email).await()
                binding.root.showSnackbar(getString(R.string.password_reset_sent))
            } catch (e: Exception) {
                binding.root.showSnackbar(e.message ?: getString(R.string.error_generic))
            }
        }
    }

    private fun setLoading(loading: Boolean) {
        binding.progressBar.visibility = if (loading) View.VISIBLE else View.GONE
        binding.btnLogin.isEnabled = !loading
        binding.etEmail.isEnabled = !loading
        binding.etPassword.isEnabled = !loading
    }
}
