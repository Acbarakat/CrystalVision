-- Nono (Backup): 《Wind》《Wind》《Dull》: Choose as many Forwards as
-- [Job (Moogle)] you control. Activate them.
local function moogles(ctx)
    return #ctx:all_matching({ kind = "Character", scope = "mine", job = "Moogle" })
end
return {
    activated = {
        cp_cost = { "Wind", "Wind" },
        dull_source = true,
        condition = function(ctx) return ctx:has_target({ kind = "Forward" }) end,
        on_resolve = function(ctx)
            for _, target in ipairs(ctx:choose_targets({
                kind = "Forward", count = moogles(ctx),
            })) do
                target:activate()
            end
        end,
    },
}
