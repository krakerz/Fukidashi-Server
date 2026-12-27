pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }

    versionCatalogs {
        // The contract's catalog, so its library build (which looks up "mihonx", else "libs") works unchanged.
        create("libs") { from(files("../komakit-plugin-api/gradle/libs.versions.toml")) }
        create("fk") { from(files("gradle/fk.versions.toml")) }
    }
}

rootProject.name = "komakit-fukidashi"

include(":app")
include(":plugin-contract")
project(":plugin-contract").projectDir = file("../komakit-plugin-api/contract")
include(":plugin-api")
project(":plugin-api").projectDir = file("../komakit-plugin-api/library")
