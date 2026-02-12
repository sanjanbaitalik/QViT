"""Bit-packing / unpacking helpers for quantised integer tensors.

Supports INT4 and INT2 (and arbitrary small bit-widths) with both
two's-complement (signed) and unsigned representations.
"""

from __future__ import annotations

import torch


def int_to_bits(
    q_int: torch.Tensor,
    num_bits: int,
    signed: bool = True,
    twos_complement: bool = True,
) -> torch.Tensor:
    """Convert an integer tensor to a binary bit-plane tensor.

    Parameters
    ----------
    q_int : Tensor (int32 or long)
        Quantised integers.
    num_bits : int
        Number of bits per value (e.g. 4 or 2).
    signed : bool
        Whether the integers are signed.
    twos_complement : bool
        Use two's-complement encoding for negative values.

    Returns
    -------
    bits : Tensor  (shape ``[..., num_bits]``, dtype ``torch.int8``)
        ``bits[..., 0]`` is the LSB, ``bits[..., num_bits-1]`` is the MSB
        (sign bit for signed two's-complement).
    """
    q = q_int.long()

    if signed and twos_complement:
        # Map negatives → unsigned two's-complement representation
        mask = (1 << num_bits) - 1
        q = q & mask  # works for negative values thanks to Python/torch bit ops

    bits = torch.zeros(*q.shape, num_bits, dtype=torch.int8, device=q.device)
    for b in range(num_bits):
        bits[..., b] = ((q >> b) & 1).to(torch.int8)

    return bits


def bits_to_int(
    bits: torch.Tensor,
    num_bits: int,
    signed: bool = True,
    twos_complement: bool = True,
) -> torch.Tensor:
    """Inverse of :func:`int_to_bits`.

    Parameters
    ----------
    bits : Tensor  ([..., num_bits], values in {0, 1})
    num_bits : int
    signed, twos_complement : bool

    Returns
    -------
    q_int : Tensor (int32)
    """
    q = torch.zeros(bits.shape[:-1], dtype=torch.long, device=bits.device)
    for b in range(num_bits):
        q = q + (bits[..., b].long() << b)

    if signed and twos_complement:
        # If MSB is 1 → negative number
        neg_mask = bits[..., num_bits - 1].bool()
        q[neg_mask] = q[neg_mask] - (1 << num_bits)

    return q.to(torch.int32)


def flip_bit(
    q_int: torch.Tensor,
    bit_index: int,
    num_bits: int,
    signed: bool = True,
) -> torch.Tensor:
    """Flip a single bit at *bit_index* (0 = LSB) for every element.

    Parameters
    ----------
    q_int : Tensor (int32)
    bit_index : int
        Which bit to flip (0-indexed from LSB).
    num_bits : int
        Total bit-width (needed for clamp / re-interpretation).
    signed : bool
        Whether the representation is signed.

    Returns
    -------
    q_flipped : Tensor (int32)
    """
    bits = int_to_bits(q_int, num_bits, signed=signed)
    bits[..., bit_index] = 1 - bits[..., bit_index]
    q_flipped = bits_to_int(bits, num_bits, signed=signed)
    return q_flipped


def flip_bit_at_indices(
    q_int: torch.Tensor,
    flat_index: int,
    bit_index: int,
    num_bits: int,
    signed: bool = True,
) -> torch.Tensor:
    """Flip one bit for a single element (identified by its flat index).

    Parameters
    ----------
    q_int : Tensor (any shape, int32)
    flat_index : int
        Index into the flattened weight tensor.
    bit_index : int
        Which bit to flip (0 = LSB).
    num_bits, signed : as above.

    Returns
    -------
    q_out : Tensor – same shape as *q_int* with one bit flipped.
    """
    q_out = q_int.clone()
    q_flat = q_out.view(-1)

    elem = q_flat[flat_index].unsqueeze(0)
    bits = int_to_bits(elem, num_bits, signed=signed)
    bits[..., bit_index] = 1 - bits[..., bit_index]
    q_flat[flat_index] = bits_to_int(bits, num_bits, signed=signed).squeeze(0)

    return q_out
