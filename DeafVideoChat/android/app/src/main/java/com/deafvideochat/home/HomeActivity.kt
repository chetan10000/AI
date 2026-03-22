package com.deafvideochat.home

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.text.Editable
import android.text.TextWatcher
import android.view.Menu
import android.view.MenuItem
import android.view.View
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import com.deafvideochat.R
import com.deafvideochat.call.IncomingCallActivity
import com.deafvideochat.databinding.ActivityHomeBinding
import com.deafvideochat.models.CallSession
import com.deafvideochat.models.CallStatus
import com.deafvideochat.models.User
import com.deafvideochat.settings.SettingsActivity
import com.deafvideochat.utils.showSnackbar
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.database.*
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await

class HomeActivity : AppCompatActivity() {

    private lateinit var binding: ActivityHomeBinding
    private lateinit var contactsAdapter: ContactsAdapter
    private val auth by lazy { FirebaseAuth.getInstance() }
    private val db by lazy { FirebaseDatabase.getInstance().reference }

    private val allContacts = mutableListOf<User>()
    private var currentUser: User? = null
    private var incomingCallListener: ValueEventListener? = null

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        val allGranted = permissions.values.all { it }
        if (!allGranted) {
            binding.root.showSnackbar(getString(R.string.error_permissions_required))
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityHomeBinding.inflate(layoutInflater)
        setContentView(binding.root)

        setSupportActionBar(binding.toolbar)
        requestPermissions()
        loadCurrentUser()
        setupRecyclerView()
        setupSearch()
        listenForIncomingCalls()
    }

    private fun requestPermissions() {
        val required = arrayOf(
            Manifest.permission.CAMERA,
            Manifest.permission.RECORD_AUDIO
        )
        val missing = required.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isNotEmpty()) {
            permissionLauncher.launch(missing.toTypedArray())
        }
    }

    private fun loadCurrentUser() {
        val uid = auth.currentUser?.uid ?: return
        db.child("users").child(uid).addValueEventListener(object : ValueEventListener {
            override fun onDataChange(snapshot: DataSnapshot) {
                currentUser = snapshot.getValue(User::class.java)
                currentUser?.let {
                    binding.tvCurrentUser.text = it.name
                    binding.tvUserType.text = if (it.isDeaf)
                        getString(R.string.deaf_user) else getString(R.string.hearing_user)
                    // Update online status
                    db.child("users").child(uid).child("isOnline").setValue(true)
                }
                loadContacts()
            }
            override fun onCancelled(error: DatabaseError) {}
        })
    }

    private fun setupRecyclerView() {
        contactsAdapter = ContactsAdapter(
            onCallClick = { user -> initiateCall(user) },
            onProfileClick = { user -> viewProfile(user) }
        )
        binding.rvContacts.apply {
            layoutManager = LinearLayoutManager(this@HomeActivity)
            adapter = contactsAdapter
        }
    }

    private fun setupSearch() {
        binding.etSearch.addTextChangedListener(object : TextWatcher {
            override fun afterTextChanged(s: Editable?) {
                val query = s.toString().trim().lowercase()
                val filtered = if (query.isEmpty()) allContacts
                else allContacts.filter {
                    it.name.lowercase().contains(query) || it.email.lowercase().contains(query)
                }
                contactsAdapter.submitList(filtered)
                binding.tvNoContacts.visibility =
                    if (filtered.isEmpty()) View.VISIBLE else View.GONE
            }
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
        })
    }

    private fun loadContacts() {
        val uid = auth.currentUser?.uid ?: return
        binding.shimmerLayout.startShimmer()
        binding.shimmerLayout.visibility = View.VISIBLE
        binding.rvContacts.visibility = View.GONE

        db.child("users").addValueEventListener(object : ValueEventListener {
            override fun onDataChange(snapshot: DataSnapshot) {
                allContacts.clear()
                for (child in snapshot.children) {
                    val user = child.getValue(User::class.java) ?: continue
                    if (user.uid != uid) allContacts.add(user)
                }
                contactsAdapter.submitList(allContacts.toList())
                binding.shimmerLayout.stopShimmer()
                binding.shimmerLayout.visibility = View.GONE
                binding.rvContacts.visibility = View.VISIBLE
                binding.tvNoContacts.visibility =
                    if (allContacts.isEmpty()) View.VISIBLE else View.GONE
            }
            override fun onCancelled(error: DatabaseError) {
                binding.shimmerLayout.stopShimmer()
                binding.shimmerLayout.visibility = View.GONE
            }
        })
    }

    private fun initiateCall(targetUser: User) {
        val myUser = currentUser ?: return
        val callId = db.child("calls").push().key ?: return

        lifecycleScope.launch {
            try {
                val call = CallSession(
                    callId = callId,
                    callerId = myUser.uid,
                    callerName = myUser.name,
                    callerPhoto = myUser.photoUrl,
                    receiverId = targetUser.uid,
                    receiverName = targetUser.name,
                    receiverPhoto = targetUser.photoUrl,
                    status = CallStatus.CALLING.name,
                    callerIsDeaf = myUser.isDeaf,
                    receiverIsDeaf = targetUser.isDeaf
                )
                db.child("calls").child(callId).setValue(call).await()

                val intent = com.deafvideochat.call.VideoCallActivity.newIntent(
                    context = this@HomeActivity,
                    callId = callId,
                    targetUser = targetUser,
                    isOutgoing = true,
                    isDeaf = myUser.isDeaf
                )
                startActivity(intent)
            } catch (e: Exception) {
                binding.root.showSnackbar(getString(R.string.error_call_failed))
            }
        }
    }

    private fun viewProfile(user: User) {
        val intent = Intent(this, ProfileActivity::class.java)
        intent.putExtra("user", user)
        startActivity(intent)
    }

    private fun listenForIncomingCalls() {
        val uid = auth.currentUser?.uid ?: return
        incomingCallListener = db.child("calls")
            .orderByChild("receiverId")
            .equalTo(uid)
            .addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    for (child in snapshot.children) {
                        val call = child.getValue(CallSession::class.java) ?: continue
                        if (call.status == CallStatus.CALLING.name) {
                            val intent = Intent(this@HomeActivity, IncomingCallActivity::class.java)
                            intent.putExtra("callSession", call)
                            intent.flags = Intent.FLAG_ACTIVITY_NEW_TASK or
                                    Intent.FLAG_ACTIVITY_SINGLE_TOP
                            startActivity(intent)
                        }
                    }
                }
                override fun onCancelled(error: DatabaseError) {}
            })
    }

    override fun onCreateOptionsMenu(menu: Menu): Boolean {
        menuInflater.inflate(R.menu.home_menu, menu)
        return true
    }

    override fun onOptionsItemSelected(item: MenuItem): Boolean {
        return when (item.itemId) {
            R.id.action_settings -> {
                startActivity(Intent(this, SettingsActivity::class.java))
                true
            }
            R.id.action_logout -> {
                logout()
                true
            }
            else -> super.onOptionsItemSelected(item)
        }
    }

    private fun logout() {
        val uid = auth.currentUser?.uid
        uid?.let { db.child("users").child(it).child("isOnline").setValue(false) }
        auth.signOut()
        startActivity(Intent(this, com.deafvideochat.auth.LoginActivity::class.java))
        finishAffinity()
    }

    override fun onDestroy() {
        super.onDestroy()
        incomingCallListener?.let {
            db.child("calls").removeEventListener(it)
        }
        val uid = auth.currentUser?.uid
        uid?.let { db.child("users").child(it).child("isOnline").setValue(false) }
    }
}
