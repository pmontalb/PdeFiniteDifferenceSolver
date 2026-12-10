#pragma once

#include <cassert>

#ifndef PDE_ASSUME
	#ifndef NDEBUG
		#define PDE_ASSUME(expr) assert(expr)
	#else
		#if defined(__has_cpp_attribute) && !defined(__CUDACC__)
			#if __cplusplus >= 202302L && __has_cpp_attribute(assume) >= 202207L
				#define PDE_ASSUME(expr) [[assume(expr)]]
			#endif
		#endif
		#ifndef PDE_ASSUME
			#if defined(_MSC_VER) && !defined(__clang__) && !defined(__CUDACC__)
				#define PDE_ASSUME(expr) __assume(expr)
			#elif (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
				#define PDE_ASSUME(expr)                                                                                                                                                               \
					do                                                                                                                                                                                 \
					{                                                                                                                                                                                  \
						if (!(expr))                                                                                                                                                                   \
							__builtin_unreachable();                                                                                                                                                   \
					} while (false)
			#else
				#define PDE_ASSUME(expr) static_cast<void>(0)
			#endif
		#endif
	#endif
#endif

#ifndef PDE_ALWAYS_INLINE
	#if !defined(NDEBUG)
		#define PDE_ALWAYS_INLINE		   inline
		#define PDE_NOEXCEPT_ALWAYS_INLINE noexcept
	#elif defined(__clang__)
		#define PDE_ALWAYS_INLINE		   __attribute__((__always_inline__)) inline
		#define PDE_NOEXCEPT_ALWAYS_INLINE __attribute__((__always_inline__)) noexcept
	#elif defined(__GNUC__)
		#define PDE_ALWAYS_INLINE		   __attribute__((__always_inline__)) inline
		#define PDE_NOEXCEPT_ALWAYS_INLINE noexcept __attribute__((__always_inline__))
	#elif defined(_MSC_VER)
		#define PDE_ALWAYS_INLINE		   __forceinline
		#define PDE_NOEXCEPT_ALWAYS_INLINE noexcept [[msvc::forceinline]]
	#else
		#define PDE_ALWAYS_INLINE		   inline
		#define PDE_NOEXCEPT_ALWAYS_INLINE noexcept
	#endif
#endif
