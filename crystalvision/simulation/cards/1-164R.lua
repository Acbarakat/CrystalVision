-- Tidus: on attack, your Water Forwards gain +1000 power this turn.
return { on_attack = function(ctx)
    for _, f in ipairs(ctx:forwards("mine")) do
        if f:has_element("Water") then f:gain_power(1000) end
    end
end }
