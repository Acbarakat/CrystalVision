-- Cyan (11-003R): EX BURST When Cyan enters the field, you may search for 1
-- [Job (Samurai)] or [Card Name (Samurai)] other than [Card Name (Cyan)] and
-- add it to your hand.
-- When a [Job (Samurai)] or a [Card Name (Samurai)] you control attacks, deal
-- 1000 damage for each [Job (Samurai)] or [Card Name (Samurai)] you control to
-- all the Forwards opponent controls.
local SAMURAI = { { job = "Samurai" }, { name = "Samurai" } }
local function find(ctx)
    if not ctx:may() then return end
    local card = ctx:search({ any_of = SAMURAI, exclude_name = "Cyan" })
    if card then ctx:add_to_hand(card) end
end
return {
    on_enter = find,
    on_ex_burst = find,
    global_attack = true,
    on_attack = function(ctx)
        local attacker = ctx:attacked_forward()
        local samurai = false
        for _, mine in ipairs(ctx:all_matching({ scope = "mine", any_of = SAMURAI })) do
            if mine:same_as(attacker) then samurai = true end
        end
        if not samurai then return end
        local damage = 1000 * ctx:count({ scope = "mine", any_of = SAMURAI })
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:deal_damage(damage)
        end
    end,
}
