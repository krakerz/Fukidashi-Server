import com.diffplug.gradle.spotless.SpotlessExtension

plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.android.library) apply false
    alias(libs.plugins.kotlin.jvm) apply false
    alias(libs.plugins.kotlin.serialization) apply false
    alias(libs.plugins.spotless)
}

val ktlintVersion = libs.versions.ktlint.get()

allprojects {
    apply(plugin = "com.diffplug.spotless")

    // The contract library is formatted and checked in its own repository.
    if (project.path != ":plugin-api" && project.path != ":plugin-contract") {
        extensions.configure<SpotlessExtension> {
            kotlin {
                target("src/**/*.kt")
                // KomaKit packages use the rie_zel.* app id prefix, which the package-name rule rejects
                ktlint(ktlintVersion).editorConfigOverride(mapOf("ktlint_standard_package-name" to "disabled"))
                trimTrailingWhitespace()
                endWithNewline()
            }

            kotlinGradle {
                target("*.kts")
                ktlint(ktlintVersion)
                trimTrailingWhitespace()
                endWithNewline()
            }

            format("xml") {
                target("src/**/*.xml")
                trimTrailingWhitespace()
                endWithNewline()
            }
        }
    }
}
