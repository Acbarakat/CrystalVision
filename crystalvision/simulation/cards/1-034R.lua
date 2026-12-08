-- Orran: Special Ability 《S》《Ice》《Ice》《Ice》《Dull》:
-- Dull all the Forwards opponent controls.
return {
    activated = {
        cp_cost = { "Ice", "Ice", "Ice" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:forwards("opponent")) do
                forward:dull()
            end
        end,
    },
}
