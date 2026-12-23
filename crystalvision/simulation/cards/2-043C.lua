-- Hurdy (Backup): 《Ice》《Ice》《Dull》: Dull all the Forwards with a cost
-- equal to the number of [Job (Moogle)] you control.
return {
    activated = {
        cp_cost = { "Ice", "Ice" },
        dull_source = true,
        on_resolve = function(ctx)
            local moogles = #ctx:all_matching({
                kind = "Character", scope = "mine", job = "Moogle",
            })
            for _, forward in ipairs(ctx:all_matching({
                kind = "Forward", min_cost = moogles, max_cost = moogles,
            })) do
                forward:dull()
            end
        end,
    },
}
