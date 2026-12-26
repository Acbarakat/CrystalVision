-- Archer (4-056R): When Archer enters the field, deal 1000 damage to all the
-- Forwards opponent controls.
-- 《風》《ダル》, put Archer into the Break Zone: Deal 2000 damage to all the
-- Forwards opponent controls.
local function volley(ctx, amount)
    for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
        forward:deal_damage(amount)
    end
end

return {
    on_enter = function(ctx) volley(ctx, 1000) end,
    activated = {
        cp_cost = { "Wind" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx) volley(ctx, 2000) end,
    },
}
