-- Mime: on your Attack Phase start, name an Element other than Light/Dark and
-- become it until end of turn; when Mime attacks in a party, draw 1 card.
return { on_attack_phase_start = function(ctx)
    ctx:source():set_named_element(ctx:choose_element(true))
end,
    on_attack = function(ctx)
        if ctx:is_party_attack() then ctx:draw(1) end
    end }
