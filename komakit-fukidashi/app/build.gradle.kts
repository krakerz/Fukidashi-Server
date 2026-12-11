import java.util.Base64

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.serialization)
}

// The plugin ships with the server, so its version is the server's: ../Cargo.toml -> M.m.p, versionCode M*10000+m*100+p.
val serverVersion: Triple<Int, Int, Int> =
    run {
        val cargo = rootProject.file("../Cargo.toml")
        val versionLine = Regex("""^version\s*=\s*"(\d+)\.(\d+)\.(\d+)"$""")
        var inPackage = false
        var found: Triple<Int, Int, Int>? = null
        for (raw in cargo.readLines()) {
            val line = raw.trim()
            if (line.startsWith("[")) {
                if (inPackage) break
                inPackage = line == "[package]"
                continue
            }
            if (inPackage && line.startsWith("version")) {
                val match =
                    versionLine.matchEntire(line)
                        ?: throw GradleException("Cargo.toml: package version must look like M.m.p (no pre-release suffix): $line")
                val (major, minor, patch) = match.destructured
                found = Triple(major.toInt(), minor.toInt(), patch.toInt())
                break
            }
        }
        val version = found ?: throw GradleException("Cargo.toml: no package version found")
        if (version.second >= 100 || version.third >= 100) {
            throw GradleException(
                "Cargo.toml: minor and patch must be below 100 for the versionCode, got ${version.first}.${version.second}.${version.third}",
            )
        }
        version
    }
val pluginVersionName = "${serverVersion.first}.${serverVersion.second}.${serverVersion.third}"
val pluginVersionCode = serverVersion.first * 10000 + serverVersion.second * 100 + serverVersion.third

// Release signing: all four KOMAKIT_PLUGIN_* variables, or none (then the release APK is unsigned).
val signingKeystore: String? = System.getenv("KOMAKIT_PLUGIN_KEYSTORE")?.takeIf { it.isNotBlank() }
val signingSettings =
    if (signingKeystore != null) {
        fun required(name: String): String =
            System.getenv(name)?.takeIf { it.isNotBlank() }
                ?: throw GradleException("KOMAKIT_PLUGIN_KEYSTORE is set but $name is missing")
        val keystoreFile = rootProject.file("signing/release.p12")
        keystoreFile.parentFile.mkdirs()
        keystoreFile.writeBytes(Base64.getMimeDecoder().decode(signingKeystore))
        listOf(
            keystoreFile,
            required("KOMAKIT_PLUGIN_KEYSTORE_PASSWORD"),
            required("KOMAKIT_PLUGIN_KEY_ALIAS"),
            required("KOMAKIT_PLUGIN_KEY_PASSWORD"),
        )
    } else {
        logger.warn("KOMAKIT_PLUGIN_KEYSTORE is not set: the release APK will be unsigned")
        null
    }

android {
    namespace = "rie_zel.komakit.fukidashi"

    val (compileMajor, compileMinor) =
        libs.versions.android.sdk.compile.get().split(".", limit = 2).let {
            it[0].toInt() to it.getOrNull(1)?.toInt()
        }
    compileSdk {
        version = release(compileMajor) { minorApiLevel = compileMinor }
    }

    defaultConfig {
        applicationId = "rie_zel.komakit.fukidashi"
        minSdk =
            libs.versions.android.sdk.min
                .get()
                .toInt()
        targetSdk =
            libs.versions.android.sdk.target
                .get()
                .toInt()
        versionCode = pluginVersionCode
        versionName = pluginVersionName
    }

    buildFeatures {
        buildConfig = true
    }

    signingConfigs {
        if (signingSettings != null) {
            create("release") {
                storeFile = signingSettings[0] as File
                storeType = "pkcs12"
                storePassword = signingSettings[1] as String
                keyAlias = signingSettings[2] as String
                keyPassword = signingSettings[3] as String
            }
        }
    }

    buildTypes {
        release {
            // No R8: the contract's serializers and the service class must survive as they are.
            isMinifyEnabled = false
            if (signingSettings != null) signingConfig = signingConfigs.getByName("release")
        }
    }

    compileOptions {
        val java = JavaVersion.toVersion(libs.versions.java.get())
        sourceCompatibility = java
        targetCompatibility = java
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(
            org.jetbrains.kotlin.gradle.dsl.JvmTarget
                .fromTarget(libs.versions.java.get()),
        )
    }
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
}

val signed = signingSettings != null
val releaseApkDir = layout.buildDirectory.dir("outputs/apk/release")
val distDir = rootProject.layout.buildDirectory.dir("dist")

tasks.register<Copy>("distApk") {
    description = "Copies the release APK to build/dist under its release asset name."
    dependsOn("assembleRelease")
    from(releaseApkDir) { include("*.apk") }
    into(distDir)
    rename { "fukidashi-komakit-plugin-v$pluginVersionName-release${if (signed) "" else "-unsigned"}.apk" }
    doFirst {
        val apks =
            releaseApkDir
                .get()
                .asFile
                .listFiles { f -> f.extension == "apk" }
                .orEmpty()
        if (apks.size != 1) throw GradleException("Expected exactly one release APK in ${releaseApkDir.get().asFile}, found ${apks.size}")
    }
}

dependencies {
    implementation(project(":plugin-api"))
    implementation(fk.okhttp)

    testImplementation(libs.bundles.test)
    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(fk.okhttp.mockwebserver)
    testRuntimeOnly(libs.junit.platform.launcher)
}
