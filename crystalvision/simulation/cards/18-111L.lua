-- Basch (18-111L): When Basch enters the field, you may receive 1 point of
-- damage. When you do so, search for 1 Fire or Earth Character other than
-- [Card Name (Basch)] and add it to your hand.
-- Damage 3 -- Basch gains +1000 power and Brave.
-- Damage 5 -- When Basch attacks, choose 1 Forward opponent controls. Deal it
-- 8000 damage.
local HURT = { min_damage = 3 }
return {
    power_grants = { { amount = 1000, scale = "self", condition = HURT } },
    conditional_keywords = { { keyword = "Brave", condition = HURT } },
    on_enter = function(ctx)
        if not ctx:may() then return end
        ctx:damage_player("mine", 1)
        local card = ctx:search({ kind = "Character", element = { "Fire", "Earth" }, exclude_name = "Basch" })
        if card then ctx:add_to_hand(card) end
    end,
    on_attack = function(ctx)
        if ctx:controller_damage() < 5 then return end
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(8000) end
    end,
}
