package com.deafvideochat.home

import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.ListAdapter
import androidx.recyclerview.widget.RecyclerView
import com.bumptech.glide.Glide
import com.deafvideochat.R
import com.deafvideochat.databinding.ItemContactBinding
import com.deafvideochat.models.User

class ContactsAdapter(
    private val onCallClick: (User) -> Unit,
    private val onProfileClick: (User) -> Unit
) : ListAdapter<User, ContactsAdapter.ContactViewHolder>(UserDiffCallback()) {

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ContactViewHolder {
        val binding = ItemContactBinding.inflate(
            LayoutInflater.from(parent.context), parent, false
        )
        return ContactViewHolder(binding)
    }

    override fun onBindViewHolder(holder: ContactViewHolder, position: Int) {
        holder.bind(getItem(position))
    }

    inner class ContactViewHolder(
        private val binding: ItemContactBinding
    ) : RecyclerView.ViewHolder(binding.root) {

        fun bind(user: User) {
            binding.tvName.text = user.name
            binding.tvStatus.text = if (user.isOnline)
                binding.root.context.getString(R.string.online)
            else
                binding.root.context.getString(R.string.offline)

            binding.ivOnlineIndicator.setBackgroundResource(
                if (user.isOnline) R.drawable.ic_online_dot else R.drawable.ic_offline_dot
            )

            // User type badge
            binding.tvUserType.text = if (user.isDeaf)
                binding.root.context.getString(R.string.deaf)
            else
                binding.root.context.getString(R.string.hearing)

            binding.tvUserType.setBackgroundResource(
                if (user.isDeaf) R.drawable.badge_deaf else R.drawable.badge_hearing
            )

            // Profile photo
            if (user.photoUrl.isNotEmpty()) {
                Glide.with(binding.root.context)
                    .load(user.photoUrl)
                    .placeholder(R.drawable.ic_person_placeholder)
                    .circleCrop()
                    .into(binding.ivAvatar)
            } else {
                binding.ivAvatar.setImageResource(R.drawable.ic_person_placeholder)
            }

            // Sign language badge
            if (user.isDeaf) {
                binding.tvSignLang.visibility = View.VISIBLE
                binding.tvSignLang.text = user.preferredSignLanguage
            } else {
                binding.tvSignLang.visibility = View.GONE
            }

            binding.btnVideoCall.setOnClickListener { onCallClick(user) }
            binding.root.setOnClickListener { onProfileClick(user) }
        }
    }

    class UserDiffCallback : DiffUtil.ItemCallback<User>() {
        override fun areItemsTheSame(oldItem: User, newItem: User) = oldItem.uid == newItem.uid
        override fun areContentsTheSame(oldItem: User, newItem: User) = oldItem == newItem
    }
}
