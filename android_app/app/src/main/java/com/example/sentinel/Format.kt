package com.example.sentinel

import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.util.Locale

/** "wild_boar" → "Wild Boar", "Leaf Folder Larva" stays the same. */
fun prettyClass(name: String): String =
    name.replace('_', ' ').trim().split(Regex("\\s+")).joinToString(" ") { w ->
        w.replaceFirstChar { if (it.isLowerCase()) it.titlecase(Locale.getDefault()) else it.toString() }
    }

/** 0.83 → "83%", 83.0 → "83%". */
fun pct(confidence: Double): String {
    val v = if (confidence <= 1.0) confidence * 100 else confidence
    return "${v.toInt()}%"
}

fun timeAgo(epochMillis: Long?, now: Long = System.currentTimeMillis()): String {
    if (epochMillis == null) return "—"
    val s = (now - epochMillis) / 1000
    return when {
        s < 10 -> "just now"
        s < 60 -> "${s}s ago"
        s < 3600 -> "${s / 60}m ago"
        s < 86_400 -> "${s / 3600}h ago"
        else -> "${s / 86_400}d ago"
    }
}

fun isToday(epochMillis: Long?): Boolean {
    if (epochMillis == null) return false
    val day = Instant.ofEpochMilli(epochMillis).atZone(ZoneId.systemDefault()).toLocalDate()
    return day == LocalDate.now()
}
