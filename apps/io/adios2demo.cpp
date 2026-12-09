#include "terra_definitions.hpp"

#ifdef TNG_BUILD_WITH_ADIOS2
#include <adios2.h>
#include <adios2/cxx/KokkosView.h>
#endif

#include <fstream>
#include <iomanip>
#include <optional>

#include "mpi/mpi.hpp"
#include "terra/grid/bit_masks.hpp"
#include "terra/grid/shell/spherical_shell.hpp"
#include "terra/io/xdmf.hpp"
#include "terra/shell/spherical_harmonics.hpp"
#include "terra/util/cli11_helper.hpp"
#include "terra/util/cli11_wrapper.hpp"
#include "util/bit_masking.hpp"
#include "util/filesystem.hpp"
#include "util/init.hpp"
#include "util/logging.hpp"

using terra::util::logroot;

// steering parameters for the app
struct steering_params_t
{
    std::string bp_name;
    std::string xdmf_name;
    std::string adios_config;

    bool output_xdmf = false;
    bool output_bp   = false;

    int lateral_diamond_refinement_level   = 0;
    int radial_diamond_refinement_level    = 0;
    int lateral_subdomain_refinement_level = 0;
    int radial_subdomain_refinement_level  = 0;

    int adios2_diagnostics_level = 1;
};

void process_command_line( CLI::App& app, steering_params_t& params, int argc, char** argv )
{
    app.set_config( "-c,--config" );

    app.add_option(
           "--lateral-refinement-level",
           params.lateral_diamond_refinement_level,
           "lateral refinement level per diamond" )
        ->required();

    app.add_option(
           "--radial-refinement-level", params.radial_diamond_refinement_level, "radial refinement level per diamond" )
        ->required();

    app.add_option(
           "--lateral-refinement-level-subdom",
           params.lateral_subdomain_refinement_level,
           "lateral refinement level per subdomain" )
        ->required();

    app.add_option(
           "--radial-refinement-level-subdom",
           params.radial_subdomain_refinement_level,
           "radial refinement level per subdomain" )
        ->required();

    app.add_option(
           "--adios2-diagnostics-level", params.adios2_diagnostics_level, "sets the verbosity value for the IO object" )
        ->capture_default_str();

    app.add_option( "-o,--bp-name", params.bp_name, "name for BP5 output" )->required();

    app.add_option( "-x,--xdmf-name", params.xdmf_name, "name for XDMF output" )->required();

    app.add_option( "-a,--adios-config", params.adios_config, "name for XML file with parameters for ADIOS2" );

    app.add_flag( "--output-bp", params.output_bp, "request BP5 output" );

    app.add_flag( "--output-xdmf", params.output_xdmf, "request XDMF output" );

    // parse arguments
    try
    {
        app.parse( argc, argv );
    }
    catch ( const CLI::ParseError& e )
    {
        app.exit( e );
        if ( e.get_exit_code() == static_cast< int >( CLI::ExitCodes::Success ) )
        {
            // std::cout << app.help();
            std::exit( EXIT_SUCCESS );
        }
        std::cout << "Problem with parsing CLI. Exit code " << e.get_exit_code() << std::endl;
        std::exit( EXIT_FAILURE );
    }
    app.parse( argc, argv );

    // print overview
    terra::util::print_cli_summary( app, logroot );
}

// =====================
//  EXPORT DATA as XDMF
// =====================
void export_data_as_xdmf(
    const steering_params_t&                       params,
    const terra::grid::shell::DistributedDomain&   domain,
    const terra::grid::Grid3DDataVec< double, 3 >& coords,
    const terra::grid::Grid2DDataScalar< double >& radii,
    const terra::grid::Grid4DDataScalar< double >& data,
    int                                            step )
{
    static terra::io::XDMFOutput< double > xdmf( params.xdmf_name, domain, coords, radii );
    if ( step == 0 )
    {
        xdmf.add( data, terra::io::XDMFOutput< double >::OutputTypeFloat::Float64 );
    }
    xdmf.write( step );
}

// =========================
//  EXPORT DATA with ADIOS2
// =========================
void export_data_as_bp(
    const steering_params_t&                       params,
    const terra::grid::shell::DistributedDomain&   domain,
    const terra::grid::Grid4DDataScalar< double >& data,
    bool                                           beVerbose = false )
{
#ifdef TNG_BUILD_WITH_ADIOS2

    // setup ADIOS2
    adios2::ADIOS adios( params.adios_config, MPI_COMM_WORLD );
    adios2::IO    io = adios.DeclareIO( "Adios2Writer" );
    io.SetEngine( "BPFile" );
    if ( terra::mpi::rank() == 0 && params.adios2_diagnostics_level > 0 )
    {
        io.SetParameter( "Verbose", std::to_string( params.adios2_diagnostics_level ) );
    }
    adios2::Engine bp_writer = io.Open( params.bp_name, adios2::Mode::Write );

    // define our variable
    const adios2::Dims shape{ 10u, data.extent( 1 ), data.extent( 2 ), data.extent( 3 ) };
    const adios2::Dims count{ 1u, data.extent( 1 ), data.extent( 2 ), data.extent( 3 ) };
    auto               varGlobalArray = io.DefineVariable< double >( "diamondID", shape, {}, {} );

    // mesh params
    const size_t nrad           = 1u << params.radial_diamond_refinement_level;
    const size_t ntan           = 1u << params.lateral_diamond_refinement_level;
    const size_t nrad_subdomain = nrad / ( 1u << params.radial_subdomain_refinement_level );
    const size_t ntan_subdomain = ntan / ( 1u << params.lateral_subdomain_refinement_level );

    // loop over subdomains and place it into the corresponding diamond block
    for ( const auto& [subdomain, local_subdomain_id_and_neighborhood] : domain.subdomains() )
    {
        auto [subdomain_id, neighborhood] = local_subdomain_id_and_neighborhood;
        const size_t diamond_id           = static_cast< size_t >( subdomain.diamond_id() );
        if ( beVerbose )
            logroot << "subdomain is on diamond #" << diamond_id;

        // find position of subdomain within diamond
        const size_t x_idx = static_cast< size_t >( subdomain.subdomain_x() );
        const size_t y_idx = static_cast< size_t >( subdomain.subdomain_y() );
        const size_t r_idx = static_cast< size_t >( subdomain.subdomain_r() );
        if ( beVerbose )
            logroot << ", position at (" << r_idx << ", " << x_idx << ", " << y_idx << ")" << std::endl;

        // find location of subdomain within global array
        const size_t x_start = ntan_subdomain * x_idx;
        const size_t y_start = ntan_subdomain * y_idx;
        const size_t r_start = nrad_subdomain * r_idx;

        const adios2::Dims start{ diamond_id, r_start, x_start, y_start };
        varGlobalArray.SetSelection( { start, count } );

        // slice the array by the subdomain index
        using sliceType = Kokkos::View< double***, Kokkos::LayoutRight >;
        sliceType slice = Kokkos::subview( data, subdomain_id, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL );

        if ( beVerbose )
        {
            logroot << "slice.rank      = " << slice.rank << '\n';
            logroot << "slice.extent(0) = " << slice.extent( 0 ) << '\n';
            logroot << "slice.extent(1) = " << slice.extent( 1 ) << '\n';
            logroot << "slice.extent(2) = " << slice.extent( 2 ) << '\n';
        }

        // bp_writer.Put( varGlobalArray, slice, adios2::Mode::Sync );
        bp_writer.Put( varGlobalArray, slice, adios2::Mode::Deferred );
    }

    bp_writer.Close();
#else
    Kokkos::abort(
        "No support for ADIOS2 in this executable. Please set -DTNG_BUILD_WITH_ADIOS2=ON when running cmake." );
#endif
}

// ========
//  DRIVER
// ========
int main( int argc, char** argv )
{
    terra::util::terra_initialize( &argc, &argv );

    CLI::App          app{ "Parameters for ADIOS2 demo app" };
    steering_params_t params;
    process_command_line( app, params, argc, argv );

    const auto description = "Testing data export via ADIOS2";
    logroot << "\n" << description << "\n\n";

    // ==========================
    //  MESH AND SUBDOMAIN SETUP
    // ==========================
    const int    lateral_diamond_refinement_level = app.get_option( "--lateral-refinement-level" )->as< int >();
    const int    radial_diamond_refinement_level  = app.get_option( "--radial-refinement-level" )->as< int >();
    const double rmin                             = 1.0;
    const double rmax                             = 2.0;
    const int lateral_subdomain_refinement_level  = app.get_option( "--lateral-refinement-level-subdom" )->as< int >();
    const int radial_subdomain_refinement_level   = app.get_option( "--radial-refinement-level-subdom" )->as< int >();

    const auto domain = terra::grid::shell::DistributedDomain::create_uniform(
        lateral_diamond_refinement_level,
        radial_diamond_refinement_level,
        rmin,
        rmax,
        lateral_subdomain_refinement_level,
        radial_subdomain_refinement_level,
        terra::grid::shell::subdomain_to_rank_iterate_diamond_subdomains );

    const auto subdomain_shell_coords =
        terra::grid::shell::subdomain_unit_sphere_single_shell_coords< double >( domain );

    const auto subdomain_radii = terra::grid::shell::subdomain_shell_radii< double >( domain );

    auto mask_data = terra::grid::setup_node_ownership_mask_data( domain );

    // compute derived quantities
    const size_t nrad = 1u << radial_diamond_refinement_level;
    const size_t ntan = 1u << lateral_diamond_refinement_level;
    logroot << "For the mesh we use:\n- ntan = " << ntan << "\n- nrad = " << nrad << '\n';

    const size_t num_subdomains =
        ( 1u << ( lateral_subdomain_refinement_level + 1 ) ) * ( 1u << radial_subdomain_refinement_level ) * 10u;
    logroot << "Grid partitioning:\n";
    logroot << "- # of subdomains = " << num_subdomains << '\n';

    const size_t nrad_subdomain = nrad / ( 1u << radial_subdomain_refinement_level );
    const size_t ntan_subdomain = ntan / ( 1u << lateral_subdomain_refinement_level );
    logroot << "Subdomains have:\n- ntan_subdomain = " << ntan_subdomain << "\n- nrad_subdomain = " << nrad_subdomain
            << '\n';

    const size_t num_nodes_per_subdomain = ( ntan_subdomain + 1 ) * ( ntan_subdomain + 1 ) * ( nrad_subdomain + 1 );
    logroot << "- # of nodes (including duplicates) = " << num_nodes_per_subdomain << '\n';

    // ===============================
    //  PREPARING SOME DATA TO EXPORT
    // ===============================
    terra::grid::Grid4DDataScalar< double > grid_diamond_id =
        terra::grid::shell::allocate_scalar_grid< double >( "diamond_id", domain );

    for ( const auto& [subdomain, local_subdomain_id_and_neighborhood] : domain.subdomains() )
    {
        auto [local_subdomain_id, neighborhood] = local_subdomain_id_and_neighborhood;

        const auto diamond_id = subdomain.diamond_id();

        Kokkos::parallel_for(
            "diamond_interpolation",
            terra::grid::shell::local_domain_md_range_policy_nodes( domain ),
            KOKKOS_LAMBDA( int local_subdomain_idx, int x, int y, int r ) {
                if ( local_subdomain_idx == local_subdomain_id &&
                     terra::util::has_flag(
                         mask_data( local_subdomain_id, x, y, r ), terra::grid::NodeOwnershipFlag::OWNED ) )
                {
                    grid_diamond_id( local_subdomain_idx, x, y, r ) = diamond_id;
                }
            } );
    }

    // ensure data is consistent on duplicated nodes on all subdomains
    terra::communication::shell::send_recv(
        domain, grid_diamond_id, terra::communication::CommunicationReduction::MAX );

    // =============
    //  EXPORT DATA
    // =============
    if ( params.output_xdmf )
    {
        logroot << "Exporting test data as XDMF" << std::endl;

        // for fair comparison do the connectivity and coordinate stuff once, before measuring
        export_data_as_xdmf( params, domain, subdomain_shell_coords, subdomain_radii, grid_diamond_id, 0 );

        auto time_start = std::chrono::steady_clock::now();
        export_data_as_xdmf( params, domain, subdomain_shell_coords, subdomain_radii, grid_diamond_id, 1 );
        auto time_end = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast< std::chrono::microseconds >( time_end - time_start );
        logroot << "--> time taken: " << duration.count() << " microseconds\n";
    }

    if ( params.output_bp )
    {
        logroot << "Exporting test data with ADIOS2 as BP5" << std::endl;

        auto time_start = std::chrono::steady_clock::now();
        export_data_as_bp( params, domain, grid_diamond_id );
        auto time_end = std::chrono::steady_clock::now();
        auto duration = std::chrono::duration_cast< std::chrono::microseconds >( time_end - time_start );
        logroot << "--> time taken: " << duration.count() << " microseconds\n";
    }

    logroot << "Bye :)" << std::endl;
}
