use crate::{
    metadata,
    model::Catalog,
    secure_fs::{Directory, FileAccess},
};
use rusqlite::{config::DbConfig, limits::Limit, Connection, OpenFlags, OptionalExtension};
use std::{
    ffi::OsStr,
    io,
    sync::{Arc, Mutex},
};

pub struct Database {
    _directory: Arc<Directory>,
    conn: Mutex<Connection>,
}

impl Database {
    fn connect(directory: &Directory) -> Result<Connection, String> {
        // Reject linked catalog and journal entries before handing the private profile path to SQLite.
        for name in [
            "library.sqlite3",
            "library.sqlite3-wal",
            "library.sqlite3-shm",
            "library.sqlite3-journal",
        ] {
            match directory.file(OsStr::new(name), FileAccess::Read) {
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!(
                        "Unsafe or unavailable library database file: {error}"
                    ))
                }
            }
        }
        let db = Connection::open_with_flags(
            directory.system_path().join("library.sqlite3"),
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NOFOLLOW
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(|error| error.to_string())?;
        #[cfg(unix)]
        if let Ok(file) = directory.file(OsStr::new("library.sqlite3"), FileAccess::Read) {
            use std::os::unix::io::AsRawFd;
            let _ = unsafe { libc::fchmod(file.as_raw_fd(), 0o600) };
        }
        db.set_db_config(DbConfig::SQLITE_DBCONFIG_TRUSTED_SCHEMA, false)
            .and_then(|_| db.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, true))
            .map_err(|error| error.to_string())?;
        db.set_limit(
            Limit::SQLITE_LIMIT_LENGTH,
            metadata::CATALOG_LIMIT as i32 + 4096,
        )
        .map_err(|error| error.to_string())?;
        Ok(db)
    }

    pub fn open(directory: Arc<Directory>) -> Result<(Self, Catalog), String> {
        let connection = Self::connect(&directory)?;
        connection
            .execute_batch(
                "PRAGMA journal_mode = DELETE; CREATE TABLE IF NOT EXISTS library
                (id INTEGER PRIMARY KEY CHECK (id = 1), snapshot BLOB NOT NULL);",
            )
            .map_err(|error| error.to_string())?;
        // Restrict the application query to the expected ordinary table.
        connection.query_row(
            "SELECT 1 FROM pragma_table_list WHERE schema = 'main' AND name = 'library' AND type = 'table'",
            [], |_| Ok(()),
        ).map_err(|error| format!("Unexpected library database schema: {error}"))?;
        let unexpected: i64 = connection.query_row(
            "SELECT count(*) FROM main.sqlite_schema WHERE type <> 'table' OR name <> 'library'",
            [], |row| row.get(0),
        ).map_err(|error| error.to_string())?;
        if unexpected != 0 {
            return Err("Unexpected objects in the library database schema.".into());
        }
        let catalog = connection
            .query_row(
                "SELECT snapshot FROM main.library WHERE id = 1",
                [],
                |row| {
                    let blob = row.get_ref(0)?.as_blob()?;
                    metadata::parse(blob, metadata::CATALOG_LIMIT).map_err(|error| {
                        rusqlite::Error::FromSqlConversionFailure(
                            0,
                            rusqlite::types::Type::Blob,
                            Box::new(error),
                        )
                    })
                },
            )
            .optional()
            .map_err(|error| format!("The library database could not be read: {error}"))?
            .unwrap_or_default();
        Ok((
            Self {
                _directory: directory,
                conn: Mutex::new(connection),
            },
            catalog,
        ))
    }

    pub fn save(&self, catalog: &Catalog) -> Result<(), String> {
        let data = metadata::encode(catalog, metadata::CATALOG_LIMIT - 4096)
            .map_err(|error| error.to_string())?;
        let connection = self
            .conn
            .lock()
            .map_err(|_| "Library database lock poisoned.".to_owned())?;
        connection
            .execute(
                "INSERT OR REPLACE INTO main.library (id, snapshot) VALUES (1, ?1)",
                [&data],
            )
            .map_err(|error| error.to_string())?;
        Ok(())
    }
}
