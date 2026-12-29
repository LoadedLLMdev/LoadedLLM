//! Ubuntu's libsecret talks to the desktop Secret Service over the session bus.
//! No token is passed as a program argument, environment variable or disk fallback.
use super::{wipe_bytes, Native, Result, Store, INVALID, VAULT};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::{null, null_mut};

type Error = *mut c_void;
type Text = *const c_char;

#[link(name = "secret-1")]
extern "C" {
    fn secret_schema_new(name: Text, flags: c_int, ...) -> *mut c_void;
    fn secret_schema_unref(schema: *mut c_void);
    fn secret_password_lookup_sync(
        schema: *const c_void,
        cancel: *mut c_void,
        error: *mut Error,
        ...
    ) -> *mut c_char;
    fn secret_password_free(password: *mut c_char);
    fn secret_password_store_sync(
        schema: *const c_void,
        collection: Text,
        label: Text,
        password: Text,
        cancel: *mut c_void,
        error: *mut Error,
        ...
    ) -> c_int;
    fn secret_password_clear_sync(
        schema: *const c_void,
        cancel: *mut c_void,
        error: *mut Error,
        ...
    ) -> c_int;
}

#[link(name = "glib-2.0")]
extern "C" {
    fn g_error_free(error: Error);
}

impl Native<'_> {
    fn with_schema<T>(
        &self,
        op: impl FnOnce(*const c_void, Text, *mut Error) -> Result<T>,
    ) -> Result<T> {
        let service = CString::new(self.0).map_err(|_| VAULT)?;
        // SECRET_SCHEMA_NONE and SECRET_SCHEMA_ATTRIBUTE_STRING are both zero.
        // All variadic attribute lists are NULL terminated and live through the sync call.
        unsafe {
            let schema = secret_schema_new(
                c"app.loadedllm.library.Token".as_ptr(),
                0,
                c"service".as_ptr(),
                0 as c_int,
                null::<c_char>(),
            );
            if schema.is_null() {
                return Err(VAULT);
            }
            let mut error = null_mut();
            let result = op(schema, service.as_ptr(), &mut error);
            secret_schema_unref(schema);
            if !error.is_null() {
                g_error_free(error);
                return Err(VAULT);
            }
            result
        }
    }
}

impl Store for Native<'_> {
    fn get(&self) -> Result<Option<String>> {
        self.with_schema(|schema, service, error| unsafe {
            let password = secret_password_lookup_sync(
                schema,
                null_mut(),
                error,
                c"service".as_ptr(),
                service,
                null::<c_char>(),
            );
            if password.is_null() {
                return Ok(None);
            }
            let result = CStr::from_ptr(password)
                .to_str()
                .map_err(|_| INVALID)
                .and_then(super::valid)
                .map(|s| Some(s.to_owned()));
            secret_password_free(password);
            result
        })
    }

    fn put(&self, token: &str) -> Result<()> {
        let label = CString::new(format!("LoadedLLM - {}", self.account())).map_err(|_| VAULT)?;
        let token = CString::new(token).map_err(|_| INVALID)?;
        let result = self.with_schema(|schema, service, error| unsafe {
            let saved = secret_password_store_sync(
                schema,
                null(),
                label.as_ptr(),
                token.as_ptr(),
                null_mut(),
                error,
                c"service".as_ptr(),
                service,
                null::<c_char>(),
            );
            (saved != 0).then_some(()).ok_or(VAULT)
        });
        wipe_bytes(&mut token.into_bytes_with_nul());
        result
    }

    fn remove(&self) -> Result<()> {
        self.with_schema(|schema, service, error| unsafe {
            // False without a GError means there was nothing to clear.
            secret_password_clear_sync(
                schema,
                null_mut(),
                error,
                c"service".as_ptr(),
                service,
                null::<c_char>(),
            );
            Ok(())
        })?;
        if self.get()?.is_some() {
            return Err(VAULT);
        }
        Ok(())
    }
}
