/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Insertion of keys that pack into one 64-bit integer: integers, booleans, timestamps, durations
 * and 32/64-bit decimals, whose widths, with a null bit per column where nulls are keys, add up
 * to at most 64 bits.  Equal keys are equal bits, so a row is hashed and compared as one integer,
 * read straight from the key columns, instead of through the row operators of the general path.
 *
 * The slot table and the dense IDs are those of the general path (insert.cuh).  A stored dense ID
 * is resolved to its packed key in `_packed_keys`; a transient row of the current batch is packed
 * again from the batch columns, which no thread writes.
 */

#include "common.cuh"

#include <cudf/detail/gather.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/bit>
#include <cuda/std/cstdint>
#include <cuda/stream>
#include <thrust/copy.h>
#include <thrust/for_each.h>

#include <string>
#include <vector>

namespace cudf::groupby {
namespace {

/// The bits a key of `type` takes in a packed key, or 0 if it does not pack.
int packed_bits(data_type type)
{
  switch (type.id()) {
    case type_id::BOOL8: return 1;
    case type_id::INT8:
    case type_id::INT16:
    case type_id::INT32:
    case type_id::INT64:
    case type_id::UINT8:
    case type_id::UINT16:
    case type_id::UINT32:
    case type_id::UINT64:
    case type_id::TIMESTAMP_DAYS:
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS:
    case type_id::DURATION_DAYS:
    case type_id::DURATION_SECONDS:
    case type_id::DURATION_MILLISECONDS:
    case type_id::DURATION_MICROSECONDS:
    case type_id::DURATION_NANOSECONDS:
    case type_id::DECIMAL32:
    case type_id::DECIMAL64: return static_cast<int>(cudf::size_of(type) * 8);
    // Floats are not: -0.0 equals 0.0, and NaNs equal each other, in other bits.
    default: return 0;
  }
}

/// Where the bits of a key column go in the packed key.
struct packed_key_column {
  void const* data;               ///< The first element of the column, with its offset
  bitmask_type const* null_mask;  ///< Null if the column has no null mask
  size_type null_mask_offset;
  cuda::std::uint8_t size;   ///< Bytes of an element
  cuda::std::uint8_t shift;  ///< Of the value bits
  cuda::std::int8_t null_shift;  ///< Of the null bit, or -1 if rows with a null key are excluded
  bool is_bool;                  ///< Any nonzero byte is `true`
};

struct packed_key_fn {
  packed_key_column const* columns;
  size_type num_columns;

  __device__ bool has_null(size_type row) const noexcept
  {
    for (size_type i = 0; i < num_columns; ++i) {
      auto const& column = columns[i];
      if (column.null_mask && !cudf::bit_is_set(column.null_mask, column.null_mask_offset + row)) {
        return true;
      }
    }
    return false;
  }

  /// Of a row with a null key, only where nulls are keys.
  __device__ cuda::std::uint64_t operator()(size_type row) const noexcept
  {
    cuda::std::uint64_t key = 0;
    for (size_type i = 0; i < num_columns; ++i) {
      auto const& column = columns[i];
      if (column.null_mask && !cudf::bit_is_set(column.null_mask, column.null_mask_offset + row)) {
        key |= cuda::std::uint64_t{1} << column.null_shift;
        continue;
      }
      cuda::std::uint64_t value{};
      switch (column.size) {
        case 1: value = static_cast<cuda::std::uint8_t const*>(column.data)[row]; break;
        case 2: value = static_cast<cuda::std::uint16_t const*>(column.data)[row]; break;
        case 4: value = static_cast<cuda::std::uint32_t const*>(column.data)[row]; break;
        default: value = static_cast<cuda::std::uint64_t const*>(column.data)[row]; break;
      }
      if (column.is_bool) { value = value != 0; }
      key |= value << column.shift;
    }
    return key;
  }
};

/// The finalizer of MurmurHash3, whose low bits depend on all the bits of the key.
__device__ inline hash_value_type hash_packed_key(cuda::std::uint64_t key) noexcept
{
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  key ^= key >> 33;
  key *= 0xc4ceb9fe1a85ec53ULL;
  key ^= key >> 33;
  return static_cast<hash_value_type>(key);
}

/// As `insert_fn`, of packed keys.
struct packed_insert_fn {
  detail::hash::hash_set_ref set;
  packed_key_fn pack;
  cuda::std::uint64_t const* packed_keys;  ///< Packed key per dense ID
  bool exclude_nulls;
  size_type max_distinct_keys;
  size_type* target_indices;

  __device__ void operator()(size_type row) const
  {
    if (exclude_nulls && pack.has_null(row)) {
      target_indices[row] = cudf::detail::CUDF_SIZE_TYPE_SENTINEL;
      return;
    }
    auto const key   = pack(row);
    auto const equal = [&](size_type, size_type stored) {
      return key == (stored >= max_distinct_keys ? pack(stored - max_distinct_keys)
                                                 : packed_keys[stored]);
    };
    size_type representative{};
    auto const slot =
      set.insert(max_distinct_keys + row, hash_packed_key(key), equal, representative).first;
    target_indices[row] = cuda::std::bit_cast<size_type>(slot);
  }
};

/*
 * As `finalize_new_key_fn`, of packed keys: rewrites the slot of each new key to its dense ID, and
 * stores its packed key, which is all a stored dense ID is compared by.
 */
struct finalize_new_packed_key_fn {
  size_type const* batch_local_indices;  ///< batch-local row indices of new keys
  size_type* base;                       ///< hash set storage base
  size_type const* target_indices;       ///< slot bits per batch row until finalization
  packed_key_fn pack;
  cuda::std::uint64_t* packed_keys;  ///< Packed key per dense ID
  size_type dense_id_offset;         ///< first dense ID assigned to this batch's new keys

  __device__ void operator()(size_type r) const
  {
    auto const dense_id    = dense_id_offset + r;
    auto const batch_local = batch_local_indices[r];

    auto const slot       = cuda::std::bit_cast<cuda::std::uint32_t>(target_indices[batch_local]);
    base[slot]            = dense_id;
    packed_keys[dense_id] = pack(batch_local);
  }
};

}  // namespace

bool streaming_groupby::impl::can_pack_keys(table_view const& keys, null_policy null_handling)
{
  if (keys.num_columns() == 0) { return false; }
  int bits = 0;
  for (auto const& column : keys) {
    auto const column_bits = packed_bits(column.type());
    if (column_bits == 0) { return false; }
    bits += column_bits + (null_handling == null_policy::INCLUDE ? 1 : 0);
  }
  return bits <= 64;
}

cuda::device_buffer<size_type> streaming_groupby::impl::probe_and_insert_packed(
  table_view const& batch_keys, bool use_partials, cuda::stream_ref stream)
{
  auto const batch_size = batch_keys.num_rows();
  auto const temp_mr    = cudf::get_current_device_resource_ref();

  // The layout depends only on the key types, so a key packs into the same bits in every batch.
  // A null bit is reserved where nulls are keys whether or not the column has nulls yet.
  auto const nulls_are_keys = _null_handling == null_policy::INCLUDE;
  std::vector<packed_key_column> h_columns;
  h_columns.reserve(batch_keys.num_columns());
  int shift = 0;
  for (auto const& column : batch_keys) {
    auto const size = cudf::size_of(column.type());
    packed_key_column packed{};
    packed.data             = column.head<char>() + static_cast<std::size_t>(column.offset()) * size;
    packed.null_mask        = column.nullable() ? column.null_mask() : nullptr;
    packed.null_mask_offset = column.offset();
    packed.size             = static_cast<cuda::std::uint8_t>(size);
    packed.is_bool          = column.type().id() == type_id::BOOL8;
    packed.shift            = static_cast<cuda::std::uint8_t>(shift);
    shift += packed_bits(column.type());
    packed.null_shift = -1;
    if (nulls_are_keys) { packed.null_shift = static_cast<cuda::std::int8_t>(shift++); }
    h_columns.push_back(packed);
  }
  CUDF_EXPECTS(shift <= 64, "Internal error: the keys do not pack into 64 bits.");
  auto const d_columns = cudf::detail::make_device_buffer(h_columns, stream, temp_mr);
  auto const pack = packed_key_fn{d_columns.data(), static_cast<size_type>(h_columns.size())};

  cuda::device_buffer<size_type> target_indices(stream, temp_mr, batch_size, cuda::no_init);
  cuda::device_buffer<size_type> batch_local_indices(stream, temp_mr, batch_size, cuda::no_init);

  auto* const base    = _key_set->data();
  auto const capacity = static_cast<cuda::std::uint32_t>(_key_set->size());
  thrust::for_each_n(rmm::exec_policy_nosync(stream, temp_mr),
                     cuda::counting_iterator<size_type>(0),
                     batch_size,
                     packed_insert_fn{detail::hash::hash_set_ref{base, capacity, capacity},
                                      pack,
                                      _packed_keys->data(),
                                      !nulls_are_keys,
                                      _max_distinct_keys,
                                      target_indices.data()});
  auto const new_distinct_keys = static_cast<size_type>(
    thrust::copy_if(rmm::exec_policy_nosync(stream, temp_mr),
                    cuda::counting_iterator<size_type>(0),
                    cuda::counting_iterator<size_type>(batch_size),
                    batch_local_indices.begin(),
                    is_new_key_fn{target_indices.data(), base, _max_distinct_keys}) -
    batch_local_indices.begin());

  auto const distinct_so_far = _distinct_keys.load(std::memory_order_relaxed);
  if (distinct_so_far + new_distinct_keys > _max_distinct_keys) {
    _invalidated = true;
    CUDF_FAIL("Distinct key count (" + std::to_string(distinct_so_far + new_distinct_keys) +
              ") would exceed max_distinct_keys (" + std::to_string(_max_distinct_keys) + ").");
  }
  auto const state_mr = cudf::memory_resources{_mr, temp_mr};
  ensure_aggregate_capacity(distinct_so_far + new_distinct_keys, stream, state_mr);

  if (new_distinct_keys > 0) {
    // The keys are still gathered as they are, for the result: only lookups use the packed keys.
    auto compacted = cudf::detail::gather(
      batch_keys,
      cudf::device_span<size_type const>{batch_local_indices.data(),
                                         static_cast<std::size_t>(new_distinct_keys)},
      out_of_bounds_policy::DONT_CHECK,
      cudf::negative_index_policy::NOT_ALLOWED,
      stream,
      state_mr);

    _compacted_batches.reserve(_compacted_batches.size() + 1);
    thrust::for_each_n(rmm::exec_policy_nosync(stream, temp_mr),
                       cuda::counting_iterator<size_type>(0),
                       new_distinct_keys,
                       finalize_new_packed_key_fn{batch_local_indices.data(),
                                                  base,
                                                  target_indices.data(),
                                                  pack,
                                                  _packed_keys->data(),
                                                  distinct_so_far});

    _compacted_batches.push_back(std::move(compacted));
    _distinct_keys.fetch_add(new_distinct_keys, std::memory_order_relaxed);
  }

  if (!_agg_kinds.empty()) {
    thrust::for_each_n(
      rmm::exec_policy_nosync(stream, temp_mr),
      cuda::counting_iterator<size_type>(0),
      batch_size,
      resolve_aggregate_targets{
        base, target_indices.data(), _aggregate_capacity, use_partials ? _partials_per_group : 1});
  }
  return target_indices;
}

}  // namespace cudf::groupby
