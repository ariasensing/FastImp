/*-*-c++-*-*/
/******************************************************************************
 **                                                                          **
 ** Copyright (c) 2000 Massachusetts Institute of Technology, Cambridge, MA. **
 ** All rights reserved.                                                     **
 **                                                                          **
 ******************************************************************************
  ==========================================================================
  ============================= File Info ==================================

  Author: Zhenhai Zhu
  
  Description:

  Resources:

  See also:

  const static char cvsid[] = "$Id: fftwInterface.h,v 1.1.1.1 2002/03/12 20:08:56 zhzhu Exp $";

  ==========================================================================
*/

#ifndef _FFTW_INTERFACE_H_
#define _FFTW_INTERFACE_H_

#ifndef PFFT_FFTW3

// the bundled FFTW 2.1.3 (built by pfft++/makefile)
#include "../src/fftw-2.1.3/include/fftw.h"
#include "../src/fftw-2.1.3/include/rfftw.h"

#else

/*
  The subset of the FFTW 2 API that pfft++ uses, on top of an FFTW 3 library:
  Intel oneMKL (its FFTW3 interface is in the MKL core libraries) or FFTW 3.
  Build with FFT=mkl or FFT=fftw3 (see def.makefile).

  FFTW 2 plans are not bound to arrays; FFTW 3 plans are. A plan here keeps
  the transform (rank, sizes, sign, in place or not) and an FFTW 3 plan for
  the last layout used (howmany, strides, distances): it is executed on new
  arrays with fftw_execute_dft (planned FFTW_ESTIMATE | FFTW_UNALIGNED, so
  any alignment is accepted, and planning does not touch the arrays) and
  re-planned only when the layout changes.

  Only the few FFTW 3 functions used are declared here (C linkage, the FFTW 3
  ABI), so no FFTW 3 header is needed.
*/

#include <cstdlib>
#include <cstdio>

extern "C" {
  typedef struct fftw_plan_s *pfft_fftw3_plan;
  pfft_fftw3_plan fftw_plan_many_dft(int rank, const int *n, int howmany,
				     double (*in)[2], const int *inembed,
				     int istride, int idist,
				     double (*out)[2], const int *onembed,
				     int ostride, int odist,
				     int sign, unsigned flags);
  void fftw_execute_dft(const pfft_fftw3_plan p, double (*in)[2], double (*out)[2]);
  void fftw_destroy_plan(pfft_fftw3_plan p);
}

// FFTW 2 complex: same layout as FFTW 3's double[2]
struct fftw_complex { double re, im; };
typedef double fftw_real;

// FFTW 2 and FFTW 3 use the same signs
typedef int fftw_direction;
#ifndef FFTW_FORWARD
#define FFTW_FORWARD (-1)
#define FFTW_BACKWARD (1)
#endif
// FFTW 2 planner flags (only in place / out of place matter here)
#ifndef FFTW_ESTIMATE
#define FFTW_ESTIMATE (0)
#define FFTW_MEASURE (1)
#endif
#define FFTW_OUT_OF_PLACE (0)
#define FFTW_IN_PLACE (8)
#define FFTW_USE_WISDOM (16)

// FFTW 3 flags (fftw3.h values)
#define PFFT_FFTW3_ESTIMATE (1U << 6)
#define PFFT_FFTW3_UNALIGNED (1U << 1)

struct pfft_fftw2_plan_s {
  int rank;
  int n[3];
  int sign;
  bool inPlace;
  pfft_fftw3_plan p3;            // cached FFTW 3 plan
  int howmany, istride, idist, ostride, odist;
};
typedef pfft_fftw2_plan_s *fftw_plan;
typedef pfft_fftw2_plan_s *fftwnd_plan;

inline fftw_plan pfft_fftw2_new_plan(int rank, const int *n, fftw_direction dir, int flags)
{
  if (rank < 1 || rank > 3) {
    std::fprintf(stderr, "fftwInterface.h: unsupported FFT rank %d\n", rank);
    std::abort();
  }
  fftw_plan p = new pfft_fftw2_plan_s;
  p->rank = rank;
  for (int i = 0; i < 3; ++i)
    p->n[i] = i < rank ? n[i] : 1;
  p->sign = dir;
  p->inPlace = (flags & FFTW_IN_PLACE) != 0;
  p->p3 = 0;
  p->howmany = p->istride = p->idist = p->ostride = p->odist = 0;
  return p;
}

inline void pfft_fftw2_execute(fftw_plan p, int howmany,
			       fftw_complex *in, int istride, int idist,
			       fftw_complex *out, int ostride, int odist)
{
  if (p->inPlace || out == 0) {
    out = in;
    ostride = istride;
    odist = idist;
  }
  if (p->p3 == 0 || p->howmany != howmany || p->istride != istride || p->idist != idist
      || p->ostride != ostride || p->odist != odist) {
    if (p->p3 != 0)
      ::fftw_destroy_plan(p->p3);
    p->p3 = ::fftw_plan_many_dft(p->rank, p->n, howmany,
				 reinterpret_cast<double (*)[2]>(in), 0, istride, idist,
				 reinterpret_cast<double (*)[2]>(out), 0, ostride, odist,
				 p->sign, PFFT_FFTW3_ESTIMATE | PFFT_FFTW3_UNALIGNED);
    if (p->p3 == 0) {
      std::fprintf(stderr, "fftwInterface.h: FFTW 3 planning failed (rank %d, %d x %d x %d, "
		   "howmany %d)\n", p->rank, p->n[0], p->n[1], p->n[2], howmany);
      std::abort();
    }
    p->howmany = howmany;
    p->istride = istride;
    p->idist = idist;
    p->ostride = ostride;
    p->odist = odist;
  }
  ::fftw_execute_dft(p->p3, reinterpret_cast<double (*)[2]>(in),
		     reinterpret_cast<double (*)[2]>(out));
}

// ---- 1D
inline fftw_plan fftw_create_plan(int n, fftw_direction dir, int flags)
{
  return pfft_fftw2_new_plan(1, &n, dir, flags);
}

inline fftw_plan fftw_create_plan_specific(int n, fftw_direction dir, int flags,
					   fftw_complex *, int, fftw_complex *, int)
{
  return pfft_fftw2_new_plan(1, &n, dir, flags);
}

inline void fftw(fftw_plan p, int howmany,
		 fftw_complex *in, int istride, int idist,
		 fftw_complex *out, int ostride, int odist)
{
  pfft_fftw2_execute(p, howmany, in, istride, idist, out, ostride, odist);
}

inline void fftw_one(fftw_plan p, fftw_complex *in, fftw_complex *out)
{
  pfft_fftw2_execute(p, 1, in, 1, p->n[0], out, 1, p->n[0]);
}

// C++ overload of FFTW 3's C function (different argument type)
inline void fftw_destroy_plan(fftw_plan p)
{
  if (p == 0)
    return;
  if (p->p3 != 0)
    ::fftw_destroy_plan(p->p3);
  delete p;
}

// ---- 2D / 3D (row-major, as FFTW 2's fftwnd)
inline fftwnd_plan fftwnd_create_plan(int rank, const int *n, fftw_direction dir, int flags)
{
  return pfft_fftw2_new_plan(rank, n, dir, flags);
}

inline fftwnd_plan fftw2d_create_plan(int nx, int ny, fftw_direction dir, int flags)
{
  const int n[2] = {nx, ny};
  return pfft_fftw2_new_plan(2, n, dir, flags);
}

inline fftwnd_plan fftw3d_create_plan(int nx, int ny, int nz, fftw_direction dir, int flags)
{
  const int n[3] = {nx, ny, nz};
  return pfft_fftw2_new_plan(3, n, dir, flags);
}

inline void fftwnd_one(fftwnd_plan p, fftw_complex *in, fftw_complex *out)
{
  const int total = p->n[0] * p->n[1] * p->n[2];
  pfft_fftw2_execute(p, 1, in, 1, total, out, 1, total);
}

inline void fftwnd_destroy_plan(fftwnd_plan p)
{
  fftw_destroy_plan(p);
}

#endif

#endif
