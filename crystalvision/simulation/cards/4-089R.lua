-- Barret (4-089R): Brave (printed). When a [Job (AVALANCHE Operative)] you
-- control other than Barret is put from the field into the Break Zone, deal
-- 2000 damage to all the Forwards opponent controls.
-- Satellite Beam 《S》《土》《土》《ダル》: Deal 5000 damage to all the Forwards
-- opponent controls.
local function barrage(ctx, amount)
    for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
        forward:deal_damage(amount)
    end
end

return {
    global_leave = true,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" or ctx:event_player() ~= ctx.controller then return end
        if ctx:left_card_name() == "Barret" or ctx.event.card.job ~= "AVALANCHE Operative" then return end
        barrage(ctx, 2000)
    end,
    activated = {
        cp_cost = { "Earth", "Earth" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx) barrage(ctx, 5000) end,
    },
}
